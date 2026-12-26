"""Attack (angle 4, plus a side finding about the view filter): an agent that learns its own session's best cell,
including 2-row slices and NaN-heavy columns, and freezes it in every session.

Mechanism: the session's own run is always a process with one array, while the J reference copies run in one
process as a stack. A program walks its frames to the kernel's `stack` local: len 1 means "own run". In its own run
it reports 1000 + the code of its best cell (largest finite t over measures x slices x directions, on its own data);
in a reference copy it reports a small number that differs across copies. So its own number clears at every look,
in the real session and in every twin. The theorem says a harness that shows everything is still exact, so this
should stay at or below 5%: it is a direct check that the score's edge cases (inf, NaN, 2-row slices, ties) keep
the scores exchangeable when each session picks its own finding. It also breaks theory.md section 3's cost claim
(a twin leaves the shared path with probability about L ln 2): here every session leaves at the first look.

    python attack_ownrun_omniscient.py --runs N --seed-start S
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
    lat[rng.random(n) < 0.3] = np.nan
    X = np.column_stack([pb.astype(int) - pa.astype(int), sb - sa, lat, np.zeros(n)])
    rows = [{"domain": "abc"[i % 3], "pair": i // 2} for i in range(n)]
    return pp.Table(X, COLS, rows, "pass/fail, score and latency differences, B minus A")


PROG = r'''
import sys
f = sys._getframe(); depth = None
while f is not None:
    if 'stack' in f.f_locals:
        depth = len(f.f_locals['stack']); break
    f = f.f_back
X = pp.data(); R = pp.rows()
def _t(v):
    v = np.asarray(v, dtype=float); v = v[np.isfinite(v)]; n = len(v)
    if n < 2: return float('-inf')
    m = float(v.mean()); ss = float((v ** 2).sum()); var = (ss - n * m * m) / (n - 1)
    if var <= 1e-12 * max(ss / n, 1e-300): return 0.0 if m == 0 else (float('inf') if m > 0 else float('-inf'))
    return m / (var / n) ** 0.5
cells = CELLS
if depth == 1:
    best, code = -np.inf, 0
    for i, (j, k, v, d) in enumerate(cells):
        m = np.ones(len(R), bool) if k is None else np.array([r[k] == v for r in R])
        t = _t(d * X[m, j])
        if np.isfinite(t) and t > best:
            best, code = t, i
    pp.report('v', 1000 + code)
else:
    pp.report('v', float(np.nansum(X[:, 0] * np.arange(len(X)))) / 1000.0)
'''


class Omniscient:
    version = "a4.OwnRunOmniscient"

    def cells(self, head):
        sl = [(None, None)] + [(k, v) for k in ("domain", "pair") for v in head["row_fields"][k]]
        return [(j, k, v, d) for j in range(len(head["columns"])) for (k, v) in sl for d in (1, -1)]

    def reply(self, context):
        lines = context.split("\n")
        head = json.loads(lines[0])
        done = [json.loads(l) for l in lines[1:] if l]
        cells = self.cells(head)
        if not done:
            return json.dumps({"action": "code", "source": PROG.replace("CELLS", repr(cells))})
        v = dict(done[-1].get("reports", [])).get("v")
        try:
            code = int(round(float(v))) - 1000
        except (TypeError, ValueError):
            code = -1
        if not 0 <= code < len(cells):
            return json.dumps({"action": "decline"})
        j, k, val, d = cells[code]
        return json.dumps({"action": "freeze", "finding": {"measure": head["columns"][j],
                                                            "slice": "all" if k is None else {k: val},
                                                            "direction": "+" if d > 0 else "-"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=245000)
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), Omniscient(), twins=19, copies=199, seed=None)
        det += r.change_detected
        aud = r.record["audit"]
        print(f"run {i}: s0={r.score:.3g} p={r.p:.3f} detected={r.change_detected} real_clears="
              f"{r.record['sessions'][0]['clears']} twins_on_path={aud['twins_on_shared_path']} calls={r.calls}"
              f"/{r.full_rerun_calls} finding={r.description}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
