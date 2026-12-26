"""Attack (angle 4, search mode): outcomes a user's `run` really might return: integers (np.int64), None for a failed
run (a missing value), -0.0, and rarely a huge value, so that candidate minus incumbent overflows to inf on some
example. Every system is the same system (the null).

Mechanism tried: a missing value and -0.0 must not carry a sign; an overflow makes data.unsigned_zeros raise inside
Universe._make, which refuses that comparison for every session alike; finite-but-huge differences make the t NaN
or +-inf. The agent is scripted.HillClimber (evaluates 8 candidates, promotes any with t > 2, freezes the best).

    python attack_search_edge.py --runs N --seed-start S
"""
import argparse, time
import numpy as np
import pressure_points as pp
from pressure_points.scripted import HillClimber


class EdgeWorld:
    def __init__(self, seed, n=80, huge=0.003):
        self.huge = huge
        self.rng = np.random.default_rng(seed)
        self.rates = self.rng.beta(2, 4, n)
        self.n = n

    def run(self, system, example):
        u = self.rng.random()
        if u < 0.15:
            return None                                            # a failed run
        if u < 0.15 + self.huge:
            return float(self.rng.choice([1.7e308, -1.7e308]))     # a broken metric
        k = np.int64(self.rng.binomial(3, self.rates[example]))
        return -0.0 if k == 0 and self.rng.random() < 0.5 else k

    def search(self):
        return pp.Search(self.run, list(range(self.n)), {"variant": 0},
                         rows=[{"group": i // 10} for i in range(self.n)], description="edge-valued search")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=247000)
    ap.add_argument("--huge", type=float, default=0.003)
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        r = pp.certify(EdgeWorld(a.seed_start + i, huge=a.huge).search(), HillClimber(), twins=19, copies=99, seed=None)
        det += r.change_detected
        print(f"run {i}: s0={r.score} p={r.p:.3f} detected={r.change_detected} refused="
              f"{r.record['refused_comparisons']} finding={r.description}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
