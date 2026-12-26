"""The large null read: 2,000 null runs each of the full-size table check (C3), the shared-baseline attacker against
the shipped search (C5) and the honest hill-climber (C6), then a small cost sweep over the number of twins.
Local compute only, no model calls. One JSON line per run in runs/null_read/.

    python scripts/null_read.py [--n 2000]
    python scripts/null_read.py --secret --start 30000 --out runs/null_read_secret --no-sweep
        (each certify call draws its own secret seed, as shipped; the world seeds are k = start .. start + n - 1)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import pressure_points as pp  # noqa: E402
from pressure_points.scripted import Greedy, HillClimber, SharedBaselineAttacker  # noqa: E402
from conftest import BinarySearchWorld, null_table  # noqa: E402

OUT = ROOT / "runs" / "null_read"


def num(x):
    return None if x is None else (x if math.isfinite(x) else ("inf" if x > 0 else "-inf"))


def record(r, check, k, twins):
    s0, tw = r.score, list(r.twin_scores)
    real = r.record["sessions"][0]
    top = s0 is not None and all(s0 >= t for t in tw)
    ties = sum(1 for t in tw if s0 is not None and t == s0)
    return {"check": check, "k": k, "twins": twins, "detected": r.change_detected, "p": r.p, "s0": num(s0),
            "twins_max": num(max(tw)), "real_left_path": not real["on_shared_path"], "real_clears": real["clears"],
            "twins_left_path": twins - r.record["audit"]["twins_on_shared_path"],
            "tie_any": ties > 0, "tie_at_top": top and ties > 0,
            "midrank": (1 / (1 + ties)) if (top and s0 is not None and s0 > 0) else 0.0,
            "calls": r.calls, "full_calls": r.full_rerun_calls, "runs": r.runs, "full_runs": r.full_rerun_runs,
            "silent": r.record["audit"]["silent_divergence"]}


SECRET = False


def seed(k):
    return None if SECRET else k


def table_run(k, twins=19):
    return pp.certify(null_table(k), Greedy(max_reports=36), twins=twins, copies=199, budget_bits=0.25, seed=seed(k),
                      unsafe_in_process=True)


def search_run(agent, k, twins=19, better=None):
    return pp.certify(BinarySearchWorld(k, better=better).search(), agent, twins=twins, copies=99, seed=seed(k),
                      unsafe_in_process=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--start", type=int, default=10000)
    ap.add_argument("--secret", action="store_true", help="the shipped default: a fresh secret seed per call")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--only", help="one check: C3, C5_shipped or C6")
    a = ap.parse_args()
    global SECRET
    SECRET = a.secret
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    checks = [("C3", lambda k: table_run(k)), ("C5_shipped", lambda k: search_run(SharedBaselineAttacker(), k)),
              ("C6", lambda k: search_run(HillClimber(), k))]
    for name, fn in [c for c in checks if a.only in (None, c[0])]:
        path = out / f"{name}.jsonl"
        done = {json.loads(l)["k"] for l in path.open()} if path.exists() else set()
        t0 = time.time()
        with path.open("a") as f:
            for k in range(a.start, a.start + a.n):
                if k in done:
                    continue
                f.write(json.dumps(record(fn(k), name, k, 19)) + "\n")
                f.flush()
        print(f"{name}: done in {time.time() - t0:.0f} s", flush=True)
    if a.no_sweep:
        return
    path = out / "cost_sweep.jsonl"
    with path.open("w") as f:
        for twins in (9, 19, 39):
            for k in range(20000, 20050):
                f.write(json.dumps(record(table_run(k, twins), "sweep_table", k, twins)) + "\n")
                f.write(json.dumps(record(search_run(HillClimber(), k, twins), "sweep_search_null", k, twins)) + "\n")
                f.write(json.dumps(record(search_run(HillClimber(), k, twins, better=3), "sweep_search_better", k,
                                          twins)) + "\n")
                f.flush()
    print("sweep done", flush=True)


if __name__ == "__main__":
    main()
