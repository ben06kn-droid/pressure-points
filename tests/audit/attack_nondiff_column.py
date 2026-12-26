"""Attack (angle 4, data validation): the user's table holds a measure that is not a B-minus-A difference: here the
absolute change |B - A| of a latency, and a constant "runs per task" column. A and B are the same system.

Mechanism: the twins flip the sign of every column of a row, but under the null swapping A and B leaves |B - A| (and a
constant) unchanged, so the real column is one-sided while every twin's is sign-symmetric. Freezing it with
direction "+" scores far above every twin. This breaks the documented contract of Table ("values[i, j] is measure
j's difference (B minus A)"), not the theorem; it is here because data.py accepts such a column without a word, and a
column that is non-negative on every row is something a user really might pass.

    python attack_nondiff_column.py --runs N --seed-start S [--measure abs_lat|runs]
"""
import argparse, json, time
import numpy as np
import pressure_points as pp


def null_table(seed, n=60):
    rng = np.random.default_rng(seed)
    la, lb = rng.lognormal(0, 0.5, n), rng.lognormal(0, 0.5, n)        # A and B: the same system
    d = lb - la
    X = np.column_stack([d, np.abs(d), np.full(n, 3.0)])
    rows = [{"domain": "abc"[i % 3]} for i in range(n)]
    return pp.Table(X, ["lat", "abs_lat", "runs"], rows, "latency change, B minus A")


class Freeze:
    def __init__(self, measure):
        self.measure = measure
        self.version = f"a4.FreezeNondiff({measure})"

    def reply(self, context):
        return json.dumps({"action": "freeze", "finding": {"measure": self.measure, "slice": "all",
                                                            "direction": "+"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=244000)
    ap.add_argument("--measure", default="abs_lat", choices=["abs_lat", "runs"])
    a = ap.parse_args()
    det, t0, warned = 0, time.time(), 0
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), Freeze(a.measure), twins=19, copies=199, seed=None)
        det += r.change_detected
        warned += any(w.get("code") == "column_one_sign" for w in r.record.get("warnings", []))
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"WARNED {warned} OF {a.runs}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
