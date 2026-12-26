"""The C3 diagnostic: 10,000 null runs of the full-size table check, recording every session's score and whether
and where it left the shared path. Local compute only. One JSON line per run in runs/c3_diagnostic/runs.jsonl.

    python scripts/c3_diagnostic.py [--start 30000 --n 10000]
    python scripts/c3_diagnostic.py --secret --start 50000 --out runs/c3_diagnostic_secret/runs.jsonl
        (each certify call draws its own secret seed, as shipped; the data seeds are start .. start + n - 1)
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import pressure_points as pp  # noqa: E402
from pressure_points.scripted import Greedy  # noqa: E402
from conftest import null_table  # noqa: E402


def num(x):
    return x if (x is None or isinstance(x, str) or math.isfinite(x)) else ("inf" if x > 0 else "-inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=30000)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", default=str(ROOT / "runs" / "c3_diagnostic" / "runs.jsonl"))
    ap.add_argument("--secret", action="store_true", help="the shipped default: a fresh secret seed per call")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["k"] for l in out.open()} if out.exists() else set()
    with out.open("a") as f:
        for k in range(a.start, a.start + a.n):
            if k in done:
                continue
            r = pp.certify(null_table(k), Greedy(max_reports=36), twins=19, copies=199, budget_bits=0.25,
                           seed=None if a.secret else k,
                           unsafe_in_process=True)
            ss = r.record["sessions"]
            f.write(json.dumps({"k": k, "seed_from": r.record["seed_from"], "detected": r.change_detected, "p": r.p,
                                "score": [s["score"] for s in ss],
                                "left": [not s["on_shared_path"] for s in ss],
                                "left_at": [s["left_shared_path_at"] for s in ss],
                                "clears": [s["clears"] for s in ss], "looks": [s["looks_used"] for s in ss],
                                "outcome": [s["outcome"] for s in ss],
                                "silent": r.record["audit"]["silent_divergence"],
                                "shadow_complete": r.record["audit"]["shared_path_complete"]}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
