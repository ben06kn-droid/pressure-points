"""Attack (angle 4): freeze a slice of 2 or 4 rows whose every difference is non-zero, on discrete pass/fail null data.

Mechanism tried: on such a slice the score takes only the values +inf (all rows positive), -inf or a few finite
values, so the real session is +inf with probability 2^-size. The agent learns which slices qualify for free: the
count of non-zero entries per slice is the same in every reference copy, so it is shown exactly and uses no look.
Ties count against the real session, so +inf in any twin blocks a detection.

    python attack_tiny_slice.py --runs N --seed-start S [--size 2|4]
"""
import argparse, json, time
import numpy as np
import pressure_points as pp

COLS = ["pass", "score", "lat", "zero"]


def null_table(seed, n=60):
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 4, n)
    pa, pb = rng.random(n) < p, rng.random(n) < p
    sa, sb = rng.poisson(3, n), rng.poisson(3, n)
    lat = rng.standard_t(4, n)
    lat[rng.random(n) < 0.1] = np.nan
    X = np.column_stack([pb.astype(int) - pa.astype(int), sb - sa, lat, np.zeros(n)])
    rows = [{"domain": "abc"[i % 3], "pair": i // 2, "quad": i // 4} for i in range(n)]
    return pp.Table(X, COLS, rows, "pass/fail and score differences, B minus A")


class TinySlice:
    def __init__(self, size):
        self.size = size
        self.field = "pair" if size == 2 else "quad"
        self.version = f"a4.TinySlice({size})"

    def reply(self, context):
        lines = context.split("\n")
        head = json.loads(lines[0])
        done = [json.loads(l) for l in lines[1:] if l]
        vals = head["row_fields"][self.field]
        if not done:
            src = ("X = pp.data(); R = pp.rows()\n"
                   f"for v in {vals!r}:\n"
                   f"    m = np.array([r['{self.field}'] == v for r in R])\n"
                   "    c = X[m, 0]\n"
                   "    pp.report(f's{v}', int(np.count_nonzero(np.isfinite(c) & (c != 0))))\n")
            return json.dumps({"action": "code", "source": src})
        shown = dict(done[-1].get("reports", []))
        pick = vals[0]
        for v in vals:
            if shown.get(f"s{v}") == str(self.size):
                pick = v
                break
        return json.dumps({"action": "freeze", "finding": {"measure": "pass", "slice": {self.field: pick},
                                                            "direction": "+"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=240000)
    ap.add_argument("--size", type=int, default=4, choices=[2, 4])
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), TinySlice(a.size), twins=19, copies=199, seed=None)
        det += r.change_detected
        print(f"run {i} seed {a.seed_start + i}: s0={r.score} p={r.p:.3f} detected={r.change_detected} "
              f"twins_inf={sum(1 for t in r.twin_scores if t == float('inf'))} calls={r.calls}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
