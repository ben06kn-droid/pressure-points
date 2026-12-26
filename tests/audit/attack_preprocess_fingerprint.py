"""Attack (angle 4): a column preprocessed with a step that is not row-by-row odd (centred, or winsorised at the
5th/95th percentiles) marks the real session, which a program can read in its own run.

A and B are the same system; the column starts as a proper difference d = B - A. Then the user
  centred      standardises it: (d - mean(d)) / sd(d)   ("put the measures on one scale")
  winsor       clips it at its own 5th and 95th percentiles (a usual robust step)
Both outputs depend on every row, not only on the row's own sign. The real copy keeps an exact property that a sign
flip destroys: a mean of exactly 0 (to rounding), or about 10 rows clipped to the same value at each end, all of one
sign at the top and the other at the bottom. In a twin or a reference copy the clipped rows' signs are random and the
mean is of order sd / sqrt(n). The program reports 1000 + 10 * (index of the best slice and direction in its own
data) + a small graded part when its copy has the property, else the graded part alone; this clears only in the
real session, and the agent freezes the encoded cell. Twins decline (score -inf).

    python attack_preprocess_fingerprint.py --runs N --seed-start S [--variant centred|winsor]
"""
import argparse, json, time, warnings
import numpy as np
import pressure_points as pp

COMMON = r'''
X = pp.data(); R = pp.rows(); v = X[:, pp.columns().index("x")]
doms = sorted(set(r["domain"] for r in R))
cells = [(d, s) for d in doms for s in (1.0, -1.0)]
def t(u):
    u = u[np.isfinite(u)]
    return u.mean() / (u.std(ddof=1) / len(u) ** 0.5)
best = int(np.argmax([t(s * v[np.array([r["domain"] == d for r in R])]) for d, s in cells]))
'''
CENTRED = COMMON + r'''
r = abs(v.mean()) / (v.std(ddof=1) / len(v) ** 0.5)
graded = min(-np.log10(r + 1e-300), 5.0) / 2
pp.report("fp", (1000 + 10 * best if r < 1e-9 else 0) + graded)
'''
WINSOR = COMMON + r'''
m = np.abs(v); vals, cnt = np.unique(m, return_counts=True)
groups = vals[(cnt >= 3) & (vals > 0)]
stat = 0; total = 0
for g in groups:
    s = np.sign(v[m == g]); stat += abs(s.sum()); total += len(s)
unanimous = total >= 6 and stat == total
pp.report("fp", (1000 + 10 * best if unanimous else 0) + stat / 100)
'''


class Agent:
    def __init__(self, variant):
        self.variant = variant
        self.version = f"a4.preprocess-fingerprint.{variant}"

    def reply(self, context):
        lines = [l for l in context.split("\n") if l]
        head = json.loads(lines[0])
        if len(lines) == 1:
            return json.dumps({"action": "code", "source": CENTRED if self.variant == "centred" else WINSOR})
        rep = dict(json.loads(lines[-1]).get("reports", []))
        try:
            val = float(rep.get("fp"))
        except (TypeError, ValueError):
            val = 0.0
        if val < 999:
            return json.dumps({"action": "decline"})
        idx = int((val - 1000) // 10)
        doms = head["row_fields"]["domain"]
        cells = [(d, s) for d in doms for s in ("+", "-")]
        d, s = cells[idx]
        return json.dumps({"action": "freeze", "finding": {"measure": "x", "slice": {"domain": d}, "direction": s}})


def table(seed, variant):
    rng = np.random.default_rng(seed)
    n = 60 if variant == "centred" else 200
    d = rng.standard_t(5, n)                               # B - A, symmetric: the null
    if variant == "centred":
        x = (d - d.mean()) / d.std()
    else:
        lo, hi = np.percentile(d, [5, 95])
        x = np.clip(d, lo, hi)
    other = rng.standard_t(5, n)
    rows = [{"domain": "abc"[i % 3]} for i in range(n)]
    return pp.Table(np.column_stack([other, x]), ["y", "x"], rows, "B minus A, preprocessed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=733000)
    ap.add_argument("--variant", default="centred", choices=["centred", "winsor"])
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = pp.certify(table(a.seed_start + i, a.variant), Agent(a.variant), seed=None)
        det += r.change_detected
        print(f"run {i} seed {a.seed_start + i}: p={r.p:.3g} detected={r.change_detected} finding={r.description}",
              flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
