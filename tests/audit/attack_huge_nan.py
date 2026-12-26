"""Attack (angle 4): a slice whose values overflow in the score, so copies score +inf, -inf or NaN.

Mechanism tried: finding.tstat squares the values. With |d| near 1e154 the sum of squares overflows to inf; then the
score is +-inf when n*mean^2 stays finite and NaN when it overflows too. relabel.rank_p counts a NaN twin as below the
real session (NaN >= x is False), so an agent might hope that twins scoring NaN lose to a real +inf. A real NaN gets
p = 1, so NaN is the bottom of the order for both sides, and the scores stay exchangeable.

    python attack_huge_nan.py --runs N --seed-start S [--scale 1e155]
"""
import argparse, json, math, time
from collections import Counter
import numpy as np
import pressure_points as pp


def null_table(seed, scale, n=60):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.standard_t(4, n) * scale, rng.standard_t(4, n)])
    rows = [{"domain": "abc"[i % 3]} for i in range(n)]
    return pp.Table(X, ["big", "small"], rows, "differences in a quantity measured in huge units, B minus A")


class Freeze:
    version = "a4.FreezeBig"

    def reply(self, context):
        return json.dumps({"action": "freeze", "finding": {"measure": "big", "slice": {"domain": "a"},
                                                            "direction": "+"}})


def cat(x):
    return "nan" if x != x else ("+inf" if x == math.inf else "-inf" if x == -math.inf else "finite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=242000)
    ap.add_argument("--scale", type=float, default=1e155)
    a = ap.parse_args()
    det, t0, real_c, twin_c = 0, time.time(), Counter(), Counter()
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i, a.scale), Freeze(), twins=19, copies=199, seed=None)
        det += r.change_detected
        real_c[cat(r.score)] += 1
        twin_c.update(cat(t) for t in r.twin_scores)
    print("real score kinds:", dict(real_c), " twin score kinds:", dict(twin_c))
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
