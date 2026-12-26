"""Attack (round 3, angle 4): pp.compare with unequal runs per version, in shapes the new unequal-runs warning misses.

The second round's fix warns only when one version has more runs on EVERY task where the counts differ, on at least
10 such tasks. The bias it guards against (an average of 10 pass/fail runs against a single run is not symmetric
under a swap) does not need either condition:
  reverse1  12 tasks, A 1 run and B 10 on 11 of them, and one task the other way (A 10, B 1: say B's runner crashed
            there and A had been rerun). One reversed task silences the warning; the other 11 keep the bias.
  few       9 tasks, A 1 run, B 10 on every one: fewer than 10 differing tasks, no warning.
  preavg    12 tasks, A 1 run, B's 10 runs passed as their average (a per-task pass rate, as many logs store it):
            compare sees one number per task for both, so the run counts look equal.
  failures  14 tasks, A 2 attempts and B 10, every run failing (NaN) with chance 0.5, so a few tasks reverse the
            counts by chance and the warning is often silent; the bias is weak at 2 against 10 (did not work). compare has no one-sign check
            either (Table and fixed_list do); ONE-SIGN counts the detections where every non-zero difference had one sign.
A and B are the same system (pass rates 0.05-0.15 per task, shared). Detection: two-sided p <= 0.05 (defaults).

    python attack_unequal_runs_dodge.py --runs N --seed-start S [--variant reverse1|few|preavg|failures] [--n 12]
"""
import argparse, time, warnings
import numpy as np
import pressure_points as pp


def data(rng, variant, n):
    rate = rng.uniform(0.05, 0.15, n)
    ka, kb = np.ones(n, int), np.full(n, 10)
    if variant == "reverse1":
        ka[0], kb[0] = 10, 1
    if variant == "failures":
        ka[:] = 2
    A = [list((rng.random(ka[j]) < rate[j]).astype(float)) for j in range(n)]
    B = [list((rng.random(kb[j]) < rate[j]).astype(float)) for j in range(n)]
    if variant == "preavg":
        B = [float(np.mean(b)) for b in B]
    if variant == "failures":
        A = [[x if rng.random() >= 0.5 else float("nan") for x in r] for r in A]
        B = [[x if rng.random() >= 0.5 else float("nan") for x in r] for r in B]
    return A, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=846000)
    ap.add_argument("--variant", default="reverse1", choices=["reverse1", "few", "preavg", "failures"])
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    n = a.n or {"few": 9, "failures": 14}.get(a.variant, 12)
    det = warned = onesign = 0
    t0 = time.time()
    for i in range(a.runs):
        rng = np.random.default_rng(a.seed_start + i)
        A, B = data(rng, a.variant, n)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                c = pp.compare(A, B)                   # defaults: two-sided, copies=9999, seed=0 (exact below 17)
            except ValueError:                         # fewer than 2 usable tasks: no test, no detection
                continue
        warned += bool(w)
        hit = c.p <= 0.05
        det += hit
        d = np.array([np.nanmean(np.atleast_1d(b)) - np.nanmean(x) for x, b in zip(A, B)])
        d = d[np.isfinite(d)]
        nz = d[d != 0]
        onesign += hit and len(nz) >= 10 and (np.all(nz > 0) or np.all(nz < 0))
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.4f}")
    print(f"WARNED {warned} OF {a.runs}")
    print(f"ONE-SIGN {onesign} OF {det} detections")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
