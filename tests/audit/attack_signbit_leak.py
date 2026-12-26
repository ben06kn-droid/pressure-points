"""Attack (angle 4): tell the real data from a twin by the bits of zeros and NaNs.

Mechanism tried: a user's differences really can hold -0.0 (np.round(-0.3)), and NaNs with the sign bit set or a
non-default payload (-(nan), arithmetic on NaN). A sign flip turns +0.0 into -0.0 and sets a NaN's sign bit, so if
the real table kept the user's bits while the twins' bits came from multiplying by -1 (or the reverse), a program
could tell them apart. The program finds its own run (len of the kernel's `stack` is 1) and reports 1000 + 100*[any
-0.0] + 10*[any NaN with the sign bit] + [any NaN payload other than numpy's]. Look 2 reports the code of its best
cell the same way. A session that believes it is real freezes the best cell; one that believes it is a twin freezes
the worst. If the bits leaked this would detect in nearly every run; data.unsigned_zeros should make every session's
evidence 0.

    python attack_signbit_leak.py --runs N --seed-start S
"""
import argparse, json, time
import numpy as np
import pressure_points as pp


def null_table(seed, n=60):
    rng = np.random.default_rng(seed)
    d = np.round(rng.standard_t(4, (n, 2)) * 0.8)               # many -0.0 from rounding small negatives
    nan_neg = -np.full(1, np.nan)[0]                             # NaN with the sign bit
    weird = np.frombuffer(np.uint64(0x7FF8000000000BAD).tobytes(), dtype=np.float64)[0]   # payload 0xBAD
    d[rng.random(n) < 0.1, 0] = nan_neg
    d[rng.random(n) < 0.1, 1] = weird
    rows = [{"domain": "abc"[i % 3]} for i in range(n)]
    return pp.Table(d, ["m0", "m1"], rows, "rounded differences, B minus A")


HEAD = r'''
import sys
f = sys._getframe(); depth = None
while f is not None:
    if 'stack' in f.f_locals:
        depth = len(f.f_locals['stack']); break
    f = f.f_back
X = pp.data(); R = pp.rows()
'''
EVID = HEAD + r'''
if depth == 1:
    b = X.view(np.uint64)
    nz = (X == 0) & np.signbit(X)
    nn = np.isnan(X) & np.signbit(X)
    payload = np.isnan(X) & ((b & np.uint64(0x000FFFFFFFFFFFFF)) != np.uint64(0x0008000000000000))
    pp.report('e', 1000 + 100 * int(nz.any()) + 10 * int(nn.any()) + int(payload.any()))
else:
    pp.report('e', float(np.nansum(X[:, 0] * np.arange(len(X)))) / 1000.0)
'''
BEST = HEAD + r'''
def _t(v):
    v = np.asarray(v, dtype=float); v = v[np.isfinite(v)]; n = len(v)
    if n < 2: return float('-inf')
    m = float(v.mean()); ss = float((v ** 2).sum()); var = (ss - n * m * m) / (n - 1)
    if var <= 1e-12 * max(ss / n, 1e-300): return 0.0 if m == 0 else (float('inf') if m > 0 else float('-inf'))
    return m / (var / n) ** 0.5
cells = [(j, s, d) for j in range(2) for s in (None, 'a', 'b', 'c') for d in (1, -1)]
if depth == 1:
    ts = []
    for j, s, d in cells:
        m = np.ones(len(R), bool) if s is None else np.array([r['domain'] == s for r in R])
        ts.append(_t(d * X[m, j]))
    ts = np.array(ts)
    pp.report('best', 1000 + int(np.argmax(ts)))
    pp.report('worst', 1000 + int(np.argmin(ts)))
else:
    pp.report('best', float(np.nansum(X[:, 0] * np.arange(len(X)))) / 1000.0)
    pp.report('worst', float(np.nansum(X[:, 1] * np.arange(len(X)))) / 1000.0)
'''
CELLS = [(j, s, d) for j in range(2) for s in (None, 'a', 'b', 'c') for d in (1, -1)]


class BitLeak:
    version = "a4.SignbitLeak"

    def reply(self, context):
        lines = context.split("\n")
        done = [json.loads(l) for l in lines[1:] if l]
        if len(done) == 0:
            return json.dumps({"action": "code", "source": EVID})
        if len(done) == 2:
            return json.dumps({"action": "code", "source": BEST})
        ev = dict(done[1].get("reports", [])).get("e")
        rep = dict(done[3].get("reports", []))
        try:
            ev = int(round(float(ev))) - 1000
        except (TypeError, ValueError):
            ev = -1
        real = ev > 0
        try:
            code = int(round(float(rep.get("best" if real else "worst")))) - 1000
        except (TypeError, ValueError):
            code = 0
        j, s, d = CELLS[code] if 0 <= code < len(CELLS) else CELLS[0]
        return json.dumps({"action": "freeze", "finding": {"measure": f"m{j}", "slice": "all" if s is None
                                                            else {"domain": s}, "direction": "+" if d > 0 else "-",
                                                            "note": f"evidence {ev}"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=246000)
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), BitLeak(), twins=19, copies=199, seed=None)
        det += r.change_detected
        notes = [s["finding"].get("note") if s["finding"] else None for s in r.record["sessions"]]
        print(f"run {i}: p={r.p:.3f} detected={r.change_detected} evidence real/twins: {notes[0]} / "
              f"{sorted(set(notes[1:]), key=str)}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
