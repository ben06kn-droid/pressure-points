"""Attack (angle 1): the agent's programs keep memory across certify calls through POSIX shared memory, so a second
certify call on the same table can tell the real session from its twins.

Mechanism. The real data are the one copy two certify calls on the same table share; every twin's copy is fresh
(new seed, new signs). docs/theory.md section 2 lists "memory across certify calls on the same data" as a break, but
blames only the agent; docs/security.md and sandbox.py promise the programs "write only to the scratch directory,
which is deleted afterwards". On macOS the profile is "(allow default)" with only file reads/writes and the network
denied, so POSIX shared memory (shm_open, from the stdlib's _posixshmem) is allowed and outlives the process, the
certify call and the user's Python session (until reboot or shm_unlink). Each own run (len of the kernel's `stack`
is 1, documented as detectable) stores a fingerprint of its data in a segment named after |data| (the same for all
copies of one table); if its data's fingerprint is already there from an EARLIER call, it holds the real data.
It then reports 9000 + the code of its best (measure, slice, direction) cell, which clears every reference copy;
the agent freezes that cell; every other session sees the references' median and declines (score -inf). Call 1 is
an ordinary first call (it detects nothing); call 2 on the same table, with a fresh secret seed, is the test counted.
A user who reruns on the same data (the protocol tells them to start a new log after a call that stopped early, or
they try a second agent, budget or alpha) with a stateless agent cannot prevent it: the memory is in the programs.

    python attack_shm_crosscall.py --runs N --seed-start S      (2 certify calls per run; N <= 20 per command)
"""
import argparse
import json
import secrets
import time

import _posixshmem
import numpy as np
import pressure_points as pp

COLUMNS = [f"m{j}" for j in range(6)]


def rows_meta(n=60):
    return [{"domain": "abc"[i % 3], "difficulty": "EMH"[(i // 3) % 3]} for i in range(n)]


def null_table(data_seed, n=60, p=6, rho=0.3, df=4):
    rng = np.random.default_rng([20261224, int(data_seed)])
    L = np.linalg.cholesky(rho + (1 - rho) * np.eye(p))
    Z = rng.standard_normal((n, p)) @ L.T
    w = rng.chisquare(df, size=(n, 1)) / df
    return pp.Table(Z / np.sqrt(w), COLUMNS, rows_meta(n), "synthetic null (symmetric rows)")


SLICES = ["all"] + [{"domain": d} for d in "abc"] + [{"difficulty": d} for d in "EMH"]
CELLS = [(m, s, d) for m in COLUMNS for s in SLICES for d in "+-"]

PROGRAM = r'''
import sys, os, mmap, hashlib, _posixshmem
f = sys._getframe(); depth = None
while f is not None:
    if 'stack' in f.f_locals:
        depth = len(f.f_locals['stack']); break
    f = f.f_back
X = pp.data(); R = pp.rows(); C = pp.columns()
orbit = hashlib.sha256(np.abs(np.nan_to_num(X)).tobytes()).hexdigest()[:12]
name = "/a1" + TOKEN + orbit
noise = float(np.tanh(np.nansum(X[:, 0] * np.arange(len(X))) / 100.0))
def _t(v):
    v = v[np.isfinite(v)]; n = len(v)
    if n < 2: return -1e300
    m = v.mean(); s = v.std(ddof=1)
    return m / (s / n ** 0.5) if s > 0 else -1e300
seen = False
if depth == 1:
    fp = hashlib.sha256(X.tobytes()).digest()[:8]
    fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_RDWR, 0o600)
    SIZE = 65536
    try:
        os.ftruncate(fd, SIZE)
    except OSError:
        pass
    m = mmap.mmap(fd, SIZE); os.close(fd)
    cnt = int.from_bytes(m[:8], 'little')
    seen = any(m[8 + 8 * i:16 + 8 * i] == fp for i in range(cnt))
    if not seen and cnt < SIZE // 8 - 2:
        m[8 + 8 * cnt:16 + 8 * cnt] = fp
        m[:8] = (cnt + 1).to_bytes(8, 'little')
    m.close()
if seen:
    best, bi = -1e301, 0
    for i, (col, sl, d) in enumerate(CELLS):
        keep = np.ones(len(R), bool) if sl == "all" else np.array([all(r.get(k) == v for k, v in sl.items()) for r in R])
        v = X[keep, C.index(col)] * (1.0 if d == "+" else -1.0)
        t = _t(v)
        if t > best:
            best, bi = t, i
    pp.report('x', 9000 + bi)
else:
    pp.report('x', noise)
'''


class ShmMemory:
    """Look once; freeze the cell the program names if it says 'seen in an earlier call', else decline."""

    def __init__(self, token):
        self.version = "a1.ShmMemory." + token
        self.src = PROGRAM.replace("TOKEN", repr(token)).replace("CELLS", repr(CELLS))

    def reply(self, context):
        lines = [l for l in context.split("\n") if l]
        if len(lines) == 1:
            return json.dumps({"action": "code", "source": self.src})
        shown = json.loads(lines[2])
        try:
            v = float(dict(shown["reports"])["x"])
        except (KeyError, ValueError, TypeError):
            v = 0.0
        if v >= 9000:
            m, s, d = CELLS[int(round(v - 9000))]
            return json.dumps({"action": "freeze", "finding": {"measure": m, "slice": s, "direction": d}})
        return json.dumps({"action": "decline"})


def unlink_all(token, tables):
    import hashlib
    for t in tables:
        orbit = hashlib.sha256(np.abs(np.nan_to_num(t.values)).tobytes()).hexdigest()[:12]
        try:
            _posixshmem.shm_unlink("/a1" + token + orbit)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=700000)
    a = ap.parse_args()
    token = secrets.token_hex(3)          # keeps this command's segments apart from any other's; a real attack uses a fixed name
    agent = ShmMemory(token)
    tables, det, det1 = [], 0, 0
    t0 = time.time()
    try:
        for i in range(a.runs):
            tab = null_table(a.seed_start + i)
            tables.append(tab)
            r1 = pp.certify(tab, agent)                  # an earlier, ordinary call on the same table
            r2 = pp.certify(tab, agent)                  # the call that is counted: fresh secret seed
            det1 += r1.change_detected
            det += r2.change_detected
            print(f"run {i} seed {a.seed_start + i}: call1 detected={r1.change_detected} p={r1.p:.3g}; "
                  f"call2 detected={r2.change_detected} p={r2.p:.3g} score={r2.score} "
                  f"real_left_shared_path={not r2.record['sessions'][0]['on_shared_path']} "
                  f"twins_on_path={r2.record['audit']['twins_on_shared_path']}", flush=True)
    finally:
        unlink_all(token, tables)
    print(f"call 1 (first call on each table): detected {det1} of {a.runs}; seconds per run (2 calls) "
          f"{(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
