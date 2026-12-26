"""Attack (angle 4, NOT certify: pp.compare, the tool docs/theory.md section 4 recommends for "one confirming run of
the agent's finding on new data"). A and B are the same system; a run that times out scores inf (a latency or a
perplexity of inf is common), with probability 3% in either version.

Mechanism: compare() keeps an inf difference (only NaN is dropped). In fixed.scan the sums become +-inf for every sign
vector, ss - n*mean^2 = inf - inf = NaN, so every copy's t is NaN. NaN >= NaN is False, so no copy counts as at
least as extreme: p = 1/(copies + 1) = 0.0001 with random flips, and p = 0 (impossible for an exact test) with every
sign flip (16 tasks or fewer). Detection here: p <= 0.05, one-sided, as a user checking "is B higher" would ask.

    python attack_compare_inf.py --runs N --seed-start S [--n 30]
"""
import argparse, time, warnings
import numpy as np
import pressure_points as pp

warnings.simplefilter("ignore")


def null_pair(seed, n, p_inf=0.03):
    rng = np.random.default_rng(seed)
    a, b = rng.lognormal(1, 0.3, n), rng.lognormal(1, 0.3, n)
    a[rng.random(n) < p_inf] = np.inf
    b[rng.random(n) < p_inf] = np.inf
    return list(a), list(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=248000)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    det, t0, zero, refused = 0, time.time(), 0, 0
    for i in range(a.runs):
        x, y = null_pair(a.seed_start + i, a.n)
        try:
            r = pp.compare(x, y, two_sided=False, copies=9999, seed=a.seed_start + i)
        except ValueError:                         # refused (infinite values): not a detection
            refused += 1
            continue
        det += r.p <= 0.05
        zero += r.p == 0
    print(f"p == 0 in {zero} runs")
    print(f"REFUSED {refused} OF {a.runs}")
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.3f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
