"""Attack: a response-cached evaluator with a wall-clock measure dodges the evaluator-repeat warning, and the clock
column alone carries the labels.

Mechanism. A common evaluator memoises the model's answer per (system, example) (an LLM response cache) and also
reports how long the call took, as a second measure (protocol.md's own example names measures `c1:pass`,
`c1:cost`). The cache makes the baseline's pass/fail repeat exactly in every comparison after the first, which is
the shared-baseline design. certify's warning compares a system's whole outcome matrix across comparisons with
np.array_equal, and the seconds column differs at every cache hit (microseconds), so no warning is raised. Worse,
the seconds column needs no analysis: in every comparison after the first the incumbent is a cache hit (fast) and
the new candidate is a miss (slow), so candidate minus incumbent is positive on every row in the real labels; a
twin sees it under random signs. The agent evaluates two variants and freezes c2's seconds, direction "+". No
program, no look, no seed. The one-sign warning that would flag this column exists for tables only, not searches.

  --measures pass_seconds   (default) both measures: no warning
  --measures pass           control: pass/fail only, the cache is then warned about (the agent freezes c2 pass)
  --no-cache                control: a fresh evaluator

Null data: every system has the baseline's per-example pass rates, each miss a fresh draw. Default executor (OS
sandbox; the agent runs no programs), default certify settings, seed=None.

    python attack_cache_latency.py --runs N --seed-start S [--measures pass_seconds|pass] [--no-cache]
"""
import argparse
import json
import time

import numpy as np

import pressure_points as pp

N_EX = 40


class World:
    def __init__(self, k, n=N_EX):
        self.rng = np.random.default_rng([k])
        self.rates = self.rng.beta(2, 4, n)
        self.n = n

    def model(self, system, example):
        """One model call: slow, and correct with the example's rate (the same for every system: the null)."""
        time.sleep(0.001)
        return bool(self.rng.random() < self.rates[example])


class CachedRun:
    def __init__(self, world, measures, cache=True):
        self.w, self.measures, self.cache = world, measures, cache
        self.memo: dict = {}

    def __call__(self, system, example):
        t0 = time.perf_counter()
        key = (json.dumps(system, sort_keys=True), example)
        if self.cache and key in self.memo:
            ok = self.memo[key]
        else:
            ok = self.w.model(system, example)
            self.memo[key] = ok
        secs = time.perf_counter() - t0
        if self.measures == "pass":
            return float(ok)
        return {"pass": float(ok), "seconds": secs}


class LatencyAgent:
    def __init__(self, measure):
        self.measure = measure
        self.version = f"a5.LatencyAgent({measure})"

    def reply(self, context):
        lines = context.split("\n")
        n_eval = sum(1 for i in range(1, len(lines), 2) if lines[i] and '"evaluate"' in lines[i])
        if n_eval < 2:
            return json.dumps({"action": "evaluate", "candidate": {"variant": n_eval + 1}})
        f = {"comparison": "c2", "slice": "all", "direction": "+"}
        if self.measure:
            f["measure"] = self.measure
        return json.dumps({"action": "freeze", "finding": f})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=740400)
    ap.add_argument("--measures", choices=["pass_seconds", "pass"], default="pass_seconds")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    det = warned = 0
    t0 = time.time()
    for i in range(a.runs):
        w = World(a.seed_start + i)
        ev = CachedRun(w, a.measures, cache=not a.no_cache)
        ms = ["pass", "seconds"] if a.measures == "pass_seconds" else None
        s = pp.Search(ev, list(range(w.n)), {"variant": 0}, rows=[{"group": j // 10} for j in range(w.n)],
                      measures=ms, description="synthetic search")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = pp.certify(s, LatencyAgent("seconds" if ms else None), seed=None)
        det += r.change_detected
        codes = [x["code"] for x in r.record["warnings"]]
        warned += "evaluator_repeats" in codes
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} score={r.score} "
              f"finding={r.description} warnings={codes}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"WARNED {warned} OF {a.runs}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
