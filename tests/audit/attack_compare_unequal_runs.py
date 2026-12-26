"""Attack (angle 4): pp.compare with a different number of runs per version (1 run of A, 10 of B per task).

A and B are the same system: pass/fail, each task with its own pass rate (a hard benchmark, rates 0.05-0.15). compare
accepts a list of runs per task and averages within the task; nothing in compare or its docs (docs/functions.md)
asks for the same number of runs. But mean(B's 10 runs) - A's single run is not symmetric about zero: A's one run is
0 or 1 (a rare -0.9), B's average is a small non-negative number. When A passes no task (0.9^12 = 28% of the time) every
difference is >= 0, which sign-flipped copies almost never match, so the test reports a change. The sign-flip test
assumes each difference is symmetric under the null, which holds only when both versions have the same number of
runs (theory.md section 6 says so for certify; compare neither says nor checks it).

    python attack_compare_unequal_runs.py --runs N --seed-start S [--n 12] [--runs-a 1] [--runs-b 10]
"""
import argparse, time, warnings
import numpy as np
import pressure_points as pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=731000)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--runs-a", type=int, default=1)
    ap.add_argument("--runs-b", type=int, default=10)
    ap.add_argument("--two-sided", type=int, default=1)
    a = ap.parse_args()
    det, warned, t0 = 0, 0, time.time()
    for i in range(a.runs):
        rng = np.random.default_rng(a.seed_start + i)
        rate = rng.uniform(0.05, 0.15, a.n)                       # the same rates for A and B: the null
        A = [list((rng.random(a.runs_a) < rate[j]).astype(float)) for j in range(a.n)]
        B = [list((rng.random(a.runs_b) < rate[j]).astype(float)) for j in range(a.n)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c = pp.compare(A, B, two_sided=bool(a.two_sided))   # defaults: copies=9999, seed=0 (exact below 17 tasks)
        warned += any("more runs" in str(x.message) for x in w)
        det += c.p <= 0.05
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.4f}")
    print(f"WARNED {warned} OF {a.runs}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
