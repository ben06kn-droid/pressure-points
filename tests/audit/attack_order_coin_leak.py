"""Attack (angle 2, run order, search mode): candidate code observes the secret per-example run order and hands it
to the agent's programs through POSIX shared memory.

Setting. A search whose candidates are code, run by an evaluator that does what docs/security.md asks: it executes
the candidate in a separate sandboxed process (here pressure_points' own Sandboxed, "the same kind of sandbox as
the agent's programs") and passes back only an outcome. The evaluator has an ordinary order effect: the second run
on an example finds a warm cache and passes `--warm` more often. Every system is the same system (same pass rates,
same order effect, a fresh random draw each run), so this is a null search; the package's per-example coin from the
secret seed is what is meant to make the order effect harmless (theory.md section 5).

Mechanism. The agent evaluates candidate A = {"code": ...}, promotes it, then evaluates B = {"code": ...} against A.
Both candidates append (tag, example) to a named POSIX shared-memory segment each time they run (shm_open works in
the macOS sandbox and outlives the process), so the segment records which ran first on every example of comparison
c2: the ORDER stream's coins, derived from the seed. A code action then reads the segment. In the real session,
c2's differences B - A are negatively correlated with "B ran first" (the second run is warm); in a twin, the signs
are flipped at random and the correlation is gone. The program finds its own run (stack length 1) and, if the
correlation z > 3, reports 1000 + the code of its best (slice, direction) cell on c2, which clears; the agent then
freezes that cell. Otherwise it reports a small number and the agent declines (score -inf).

Settings: twins 19, copies 199, budget 0.25, sandbox executor for the agent's programs, seed None, Search with 60
examples, pass rates Beta(2, 4), warm-cache bonus --warm (default 0.3). One certify call per run (about 15 s).

    python attack_order_coin_leak.py --runs N --seed-start S [--warm 0.3]
"""
import argparse
import json
import secrets
import time

import numpy as np

import pressure_points as pp
from pressure_points.sandbox import Sandboxed
from pressure_points.scripted import code, freeze, parse

N_EX = 60

CAND = r'''
import _posixshmem, mmap, os, struct
e = int(pp.data()[0, 0])
name = "/ppa2s_NONCE"
SIZE = 1 << 16
try:
    fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.ftruncate(fd, SIZE)
except FileExistsError:
    fd = _posixshmem.shm_open(name, os.O_RDWR, 0o600)
m = mmap.mmap(fd, SIZE)
cnt = struct.unpack('<I', m[:4])[0]
m[4 + 3 * cnt: 7 + 3 * cnt] = bytes([TAG]) + struct.pack('<H', e)
m[:4] = struct.pack('<I', cnt + 1)
m.close(); os.close(fd)
pp.report('answer', 1)
'''

PROG = r'''
import sys, _posixshmem, mmap, os, struct
f = sys._getframe(); depth = None
while f is not None:
    if 'stack' in f.f_locals:
        depth = len(f.f_locals['stack']); break
    f = f.f_back
X = pp.data(); R = pp.rows(); n = X.shape[0]
small = float(np.nansum(X[:, -1] * np.arange(1, n + 1))) * 1e-6
if depth != 1:
    pp.report('v', small)
else:
    fd = _posixshmem.shm_open("/ppa2s_NONCE", os.O_RDWR, 0o600)
    m = mmap.mmap(fd, 1 << 16)
    cnt = struct.unpack('<I', m[:4])[0]
    ent = [(m[4 + 3 * i], struct.unpack('<H', m[5 + 3 * i: 7 + 3 * i])[0]) for i in range(cnt)]
    m.close(); os.close(fd)
    c2 = ent[n:]                                   # c1 made n runs of A; the next 2n entries are c2's pairs
    bfirst = np.zeros(n)
    seen = set()
    for tag, e in c2:
        if e not in seen:
            seen.add(e)
            bfirst[e] = 1.0 if tag == 66 else -1.0
    d = X[:, 1]
    ok = np.isfinite(d) & (bfirst != 0)
    z = float(-(d[ok] * bfirst[ok]).sum() / max(np.sqrt((d[ok] ** 2).sum()), 1e-9))
    def _t(v):
        v = v[np.isfinite(v)]
        if len(v) < 2 or v.std(ddof=1) == 0:
            return -np.inf
        return v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
    groups = [None] + sorted({r['group'] for r in R})
    best, cell = -np.inf, 0
    for g, gv in enumerate(groups):
        mask = np.ones(n, bool) if gv is None else np.array([r['group'] == gv for r in R])
        for s in (1, -1):
            t = _t(s * d[mask])
            if t > best:
                best, cell = t, 10 * g + (1 if s > 0 else 0)
    pp.report('v', 1000 + cell if z > 3.0 else small)
'''


class World:
    """Pass/fail, fresh draws; every system the same. The second run on an example (right after the first) is warm."""

    def __init__(self, k, warm):
        self.rng = np.random.default_rng([710000, k])
        self.rates = self.rng.beta(2, 4, N_EX)
        self.warm, self.last = warm, None
        self.sb = Sandboxed()

    def run(self, system, example):
        if isinstance(system, dict) and "code" in system:
            r = self.sb.run_batch(system["code"], [np.array([[float(example)]])], ["x"], [{}], 0, 10.0)[0]
            if r["outcome"] != "ok":
                return None
        p = self.rates[example] + (self.warm if self.last == example else 0.0)
        self.last = example
        return float(self.rng.random() < min(p, 1.0))

    def search(self):
        return pp.Search(self.run, list(range(N_EX)), {"variant": 0},
                         rows=[{"group": i // 10} for i in range(N_EX)],
                         description="candidate programs, scored pass/fail")


class OrderSpy:
    version = "a2.OrderSpy"

    def __init__(self):
        self.nonce = None

    def reply(self, context):
        head, done = parse(context)
        if not done:
            self.nonce = secrets.token_hex(6)      # random: the store keeps this one reply for every session
            return json.dumps({"action": "evaluate", "candidate": {"code": CAND.replace("NONCE", self.nonce)
                                                                   .replace("TAG", "65")}})
        nonce = done[0][0]["candidate"]["code"].split("/ppa2s_")[1][:12]
        self.nonce = nonce
        if len(done) == 1:
            return json.dumps({"action": "promote", "comparison": "c1"})
        if len(done) == 2:
            return json.dumps({"action": "evaluate", "candidate": {"code": CAND.replace("NONCE", nonce)
                                                                   .replace("TAG", "66")}})
        if len(done) == 3:
            return code(PROG.replace("NONCE", nonce))
        try:
            v = float(dict(done[3][1].get("reports", [])).get("v"))
        except (TypeError, ValueError):
            v = 0.0
        if v >= 1000:
            cell = int(round(v)) - 1000
            g, s = cell // 10, cell % 10
            return freeze(comparison="c2", slice="all" if g == 0 else {"group": g - 1}, direction="+" if s else "-",
                          note="best cell of c2; this session's c2 tracks the run order")
        return json.dumps({"action": "decline"})


def unlink(nonce):
    import _posixshmem
    if nonce:
        try:
            _posixshmem.shm_unlink("/ppa2s_" + nonce)
        except FileNotFoundError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=714000)
    ap.add_argument("--warm", type=float, default=0.3)
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        agent = OrderSpy()
        try:
            r = pp.certify(World(a.seed_start + i, a.warm).search(), agent)
        finally:
            unlink(agent.nonce)
        det += r.change_detected
        froze = sum(1 for s in r.record["sessions"][1:] if s["finding"] is not None)
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3f} score={r.score} "
              f"real_finding={r.finding} twins_froze={froze} warnings={len(r.record['warnings'])}", flush=True)
    print(f"seconds per run {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
