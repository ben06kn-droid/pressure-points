"""Attack (round 3, angle 4; no agent): pp.compare and pp.fixed_list on rows that share a run.

A reasonable user has one run of A and R runs of B per task and lays the data out one row per (task, B run), the A
run repeated: d = B_r - A. Each row holds one run of each version, so the run counts per row are equal (compare's
unequal-runs warning stays silent) and every value is an exact difference with both signs (no one-sign warning).
But rows of one task share A's run: they are positively correlated, so the sum of the d's has a larger spread than
any per-row sign-flipped copy (which breaks the correlation), and the test rejects too often. A cluster problem,
not a numerical one; nothing in the docs says a run may not serve two rows.
  compare     a = A repeated R times per task, b = B's runs, one entry per row; pass/fail (default) or scores.
  fixed_list  three cells (pass, a 0-10 grade, log tokens), each B_r - A per row; detected = any cell certified.
Detection: p <= 0.05 (compare, two-sided) or p_adjusted <= 0.05 (fixed_list), defaults otherwise.

    python attack_shared_run_fixed.py --runs N --seed-start S [--tool compare|fixed_list] [--tasks 40] [--reps 3]
"""
import argparse, time, warnings
import numpy as np
import pressure_points as pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=844000)
    ap.add_argument("--tool", default="compare", choices=["compare", "fixed_list"])
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    T, R = a.tasks, a.reps
    det = warned = 0
    t0 = time.time()
    for i in range(a.runs):
        rng = np.random.default_rng(a.seed_start + i)
        rate = rng.uniform(0.1, 0.6, T)                               # the same law for A and B: the null
        quality = rng.normal(5, 1.5, T)
        def run(size):
            p = (rng.random(size) < rate[:, None]).astype(float)
            g = np.clip(np.round(quality[:, None] + rng.normal(0, 1.5, size)), 0, 10)
            tok = np.log(rng.lognormal(6 + quality[:, None] / 5, 0.4, size))
            return p, g, tok
        A, B = run((T, 1)), run((T, R))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if a.tool == "compare":
                c = pp.compare(list(np.repeat(A[0][:, 0], R)), list(B[0].reshape(-1)))
                hit = c.p <= 0.05
            else:
                cells = {k: (B[j] - A[j]).reshape(-1) for j, k in enumerate(["pass", "grade", "log_tokens"])}
                res = pp.fixed_list(cells)
                hit = any(v["p_adjusted"] <= 0.05 for v in res.values())
        warned += bool(w)
        det += hit
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.4f}")
    print(f"WARNED {warned} OF {a.runs}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
