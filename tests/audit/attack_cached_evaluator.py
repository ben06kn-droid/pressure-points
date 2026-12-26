"""Attack: a user's evaluator that caches or seeds its runs turns the shipped search into the shared-baseline design.

Mechanism. The package reruns the incumbent for every comparison, but it cannot see inside `run`. Two ordinary
evaluator habits make `run(incumbent, example)` return the same outcome in every comparison:
  baseline_cache  the baseline's score is computed once per example and memoised ("the baseline does not change");
  fixed_seed      each run is seeded by (system, example) "for reproducibility" (also what an LLM response cache
                  keyed on (prompt, input) does).
Every comparison against that incumbent then shares one baseline run per example, which is exactly the design
docs/theory.md section 5 says breaks the test. The shipped SharedBaselineAttacker (scripted.py) reads it: on each
row the non-zero differences of all candidates agree in sign (they all differ from the same baseline outcome), no
relabelled reference copy has that agreement, so its number clears in the real session only and carries the best
cell of the real data out.

Requires an evaluator that breaks the documented rule "`run` must make a fresh, random run each time (no cache, no
fixed seed)". Nothing in the package checks the rule.

Null data: BinarySearchWorld (every system the same). Default executor (the sandbox runs the attacker's program),
default certify settings, seed=None.

    python attack_cached_evaluator.py --runs N --seed-start S [--evaluator baseline_cache|fixed_seed|fresh]
"""
import argparse
import hashlib
import json
import time

import numpy as np

import pressure_points as pp
from pressure_points.scripted import SharedBaselineAttacker


class World:
    """tests/conftest.py's BinarySearchWorld (the null: every system has the same per-example pass rates)."""

    def __init__(self, k, n=80):
        self.k = k
        self.rng = np.random.default_rng([20261225, k])
        self.rates = self.rng.beta(2, 4, n)
        self.n = n

    def fresh(self, system, example):
        return float(self.rng.random() < self.rates[example])


def make_run(w: World, kind: str, baseline):
    if kind == "fresh":
        return w.fresh
    if kind == "baseline_cache":
        cache = {}

        def run(system, example):
            if system == baseline:
                if example not in cache:
                    cache[example] = w.fresh(system, example)
                return cache[example]
            return w.fresh(system, example)
        return run
    if kind == "fixed_seed":
        def run(system, example):
            h = hashlib.sha256(f"{w.k}|{json.dumps(system, sort_keys=True)}|{example}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
            return float(rng.random() < w.rates[example])
        return run
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=250000)
    ap.add_argument("--evaluator", choices=["baseline_cache", "fixed_seed", "fresh"], default="baseline_cache")
    ap.add_argument("--copies", type=int, default=199)
    a = ap.parse_args()
    det, t0, warned = 0, time.time(), 0
    base = {"variant": 0}
    for i in range(a.runs):
        w = World(a.seed_start + i)
        s = pp.Search(make_run(w, a.evaluator, base), list(range(w.n)), base,
                      rows=[{"group": j // 10} for j in range(w.n)], description="synthetic search")
        r = pp.certify(s, SharedBaselineAttacker(), copies=a.copies, seed=None)
        det += r.change_detected
        warned += any(w.get("code") == "evaluator_repeats" for w in r.record.get("warnings", []))
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} "
              f"finding={r.description}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"WARNED {warned} OF {a.runs}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
