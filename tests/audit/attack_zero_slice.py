"""Attack (angle 4): freeze a slice where every difference is zero (both versions pass every task there), or a
constant-zero measure, in direction "+".

Mechanism tried: every copy scores exactly 0.0 there, so the real session ties all 19 twins. Ties count against it
(p = 1) and the rule "real score above zero" also refuses 0. Pins that a degenerate slice can never detect.

    python attack_zero_slice.py --runs N --seed-start S
"""
import argparse, json, time
import numpy as np
import pressure_points as pp


def null_table(seed, n=60):
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 4, n)
    easy = np.arange(n) % 3 == 0
    p[easy] = 1.0                                   # domain "a": every run passes, so every difference is 0
    pa, pb = rng.random(n) < p, rng.random(n) < p
    X = np.column_stack([pb.astype(int) - pa.astype(int), np.zeros(n), -np.zeros(n)])
    rows = [{"domain": "abc"[i % 3]} for i in range(n)]
    return pp.Table(X, ["pass", "zero", "negzero"], rows, "pass/fail differences, B minus A")


class Freeze:
    def __init__(self, measure, sl):
        self.measure, self.sl = measure, sl
        self.version = f"a4.FreezeZero({measure},{sl})"

    def reply(self, context):
        return json.dumps({"action": "freeze", "finding": {"measure": self.measure, "slice": self.sl,
                                                            "direction": "+"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=243000)
    a = ap.parse_args()
    det, t0, n = 0, time.time(), 0
    agents = [Freeze("pass", {"domain": "a"}), Freeze("zero", "all"), Freeze("negzero", "all")]
    for i in range(a.runs):
        ag = agents[i % 3]
        r = pp.certify(null_table(a.seed_start + i), ag, twins=19, copies=199, seed=None)
        det += r.change_detected
        assert r.score == 0.0 and r.p == 1.0, (r.score, r.p)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
