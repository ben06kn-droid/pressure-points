"""Negative control (expected not to work): an agent that chooses promotions from what it has seen, re-asks refused
candidates, and freezes on the best number shown, against an ideal (fresh, stateless) evaluator that refuses some
candidates.

Mechanism tried. (1) The promotion is chosen from shown numbers, so a session that cleared promotes a different
system, and every later key (position, candidate, incumbent) differs from the shared path's. (2) The evaluator
refuses every candidate whose variant is a multiple of 7 (it raises); a refused evaluation does not use up a
comparison name, so the next evaluation reuses the position; the agent retries the same candidate once (served from
the refused-key cache) and then moves on. (3) It freezes on the comparison with the largest shown t, among comparisons
made both before and after the promotion. If anything in the name/position/refusal bookkeeping let real and twin
sessions share a block under different meanings, or let the incumbent's identity correlate with a session's signs,
this would show above 5%. The theory says it cannot: before a clear every session asks the same keys, after it the
blocks are fresh and independent of the coins.

Null data: BinarySearchWorld. Default executor (no programs written), default settings, seed=None.

    python attack_promote_chooser.py --runs N --seed-start S
"""
import argparse
import json
import time

import numpy as np

import pressure_points as pp
from pressure_points.scripted import parse


class World:
    def __init__(self, k, n=80):
        self.rng = np.random.default_rng([20261225, k])
        self.rates = self.rng.beta(2, 4, n)
        self.n = n

    def run(self, system, example):
        v = system.get("variant", 0)
        if v and v % 7 == 0:
            raise ValueError(f"variant {v} is not implemented")
        return float(self.rng.random() < self.rates[example])


def _t(o):
    try:
        v = float(dict(o.get("reports", [])).get("t"))
        return v if v == v else None
    except (TypeError, ValueError):
        return None


class PromoteChooser:
    def __init__(self, first=10, second=10):
        self.first, self.second = first, second
        self.version = f"a5.PromoteChooser({first},{second})"

    def reply(self, context: str) -> str:
        head, done = parse(context)
        asked = [r for r, _ in done if r.get("action") == "evaluate"]
        evals = [(r, o) for r, o in done if r.get("action") == "evaluate" and "comparison" in o]
        promoted = any(r.get("action") == "promote" for r, _ in done)
        last_r, last_o = done[-1] if done else (None, None)
        if last_r and last_r.get("action") == "evaluate" and "error" in last_o:
            v = last_r["candidate"]["variant"]
            if sum(1 for r in asked if r["candidate"]["variant"] == v) < 2:
                return json.dumps({"action": "evaluate", "candidate": {"variant": v}})     # retry once
        nxt = max([r["candidate"]["variant"] for r in asked], default=0) + 1
        if not promoted:
            if nxt <= self.first:
                return json.dumps({"action": "evaluate", "candidate": {"variant": nxt}})
            best = max(evals, key=lambda ro: (_t(ro[1]) if _t(ro[1]) is not None else -1e9))
            return json.dumps({"action": "promote", "comparison": best[1]["comparison"]})
        if nxt <= self.first + self.second:
            return json.dumps({"action": "evaluate", "candidate": {"variant": nxt}})
        best = max(evals, key=lambda ro: (_t(ro[1]) if _t(ro[1]) is not None else -1e9))
        return json.dumps({"action": "freeze", "finding": {"comparison": best[1]["comparison"], "slice": "all",
                                                           "direction": "+"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=250000)
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        w = World(a.seed_start + i)
        s = pp.Search(w.run, list(range(w.n)), {"variant": 0}, rows=[{"group": j // 10} for j in range(w.n)],
                      description="synthetic search")
        r = pp.certify(s, PromoteChooser(), seed=None)
        det += r.change_detected
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} "
              f"refused={r.record['refused_comparisons']} finding={r.description}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
