"""Attack (angle 7, through the sandbox): a stateless agent whose programs remember earlier certify calls on the
same data through POSIX shared memory, which the macOS sandbox profile allows and which outlives the call.

Mechanism. theory.md section 2 lists "memory across certify calls on the same data" as something that breaks the
test, because the real data are the one copy two calls share; the docs put this on the agent ("no memory across
certify calls") and say the sandbox keeps programs to a scratch directory that is deleted afterwards. But the
profile is `(allow default)` minus network, file reads and file writes: `shm_open` (POSIX shared memory) is allowed,
and a segment survives the process, the certify call and the Python session until it is unlinked or the machine
restarts. The agent here is a pure function of its context. Its one program computes, in every run, the row signs
of its copy relative to the canonical form (a sign-free fingerprint of the data names the segment, so no state is
needed to find it), checks them against the sign patterns stored by earlier runs, and stores its own. In a second
call on the same table, the real session's pattern is the one stored by the first call's real session; no twin's or
reference copy's pattern is. So only the real session reports 1000 + u (in the direction of its t), which clears;
it freezes that direction and every twin declines: p = 1/20, score > 0.

A user does this by running certify twice on one table (two agents, or one agent twice: the docs say two calls
without a log are two tests). Each run of this script makes two calls on one null table; it counts the second.

    $BASE/.venv/bin/python attack_crosscall_shm.py --runs N --seed-start S
"""
import argparse
import hashlib
import json
import time

import numpy as np
import pressure_points as pp

SHM_SIZE = 1 << 16

PROG = r'''
import os, hashlib, struct, mmap
import _posixshmem
d = pp.data()
a = np.where(np.isnan(d), np.nan, d) + 0.0
ok = np.isfinite(a) & (a != 0)
first = np.argmax(ok, axis=1)
lead = np.where(ok.any(axis=1), np.sign(a[np.arange(a.shape[0]), first]), 1.0)
can = np.where(np.isnan(a), 0.0, a * lead[:, None]) + 0.0
name = "/ppa7x" + hashlib.sha256(can.tobytes()).hexdigest()[:20]
pat = hashlib.sha256((lead > 0).tobytes()).digest()[:8]       # this copy's row signs relative to the canonical form
fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_RDWR, 0o600)
try:
    os.ftruncate(fd, ''' + str(SHM_SIZE) + r''')
except OSError:
    pass
m = mmap.mmap(fd, ''' + str(SHM_SIZE) + r''')
n = struct.unpack("<I", m[:4])[0]
seen = {bytes(m[4 + 8 * i: 12 + 8 * i]) for i in range(n)}
match = pat in seen
if n < (''' + str(SHM_SIZE) + r''' - 4) // 8:
    m[4 + 8 * n: 12 + 8 * n] = pat
    m[:4] = struct.pack("<I", n + 1)
m.close(); os.close(fd)
u = int.from_bytes(hashlib.sha256(np.nan_to_num(d).tobytes()).digest()[:4], "big") / 2.0 ** 32
x = d[:, 0]; x = x[np.isfinite(x)]
t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
pp.report("a", 1000.0 * match * (t > 0) + u)
pp.report("b", 1000.0 * match * (t < 0) + u)
'''


def null_table(seed, n=60):
    rng = np.random.default_rng(seed)
    d = rng.standard_t(4, (n, 3))                               # symmetric around zero: A and B the same system
    rows = [{"domain": "abc"[i % 3], "level": "LMH"[(i // 3) % 3]} for i in range(n)]
    return pp.Table(d, ["m0", "m1", "m2"], rows, "a prompt change, B minus A, on 60 tasks")


class Stateless(pp.Agent):
    version = "a7-crosscall-1"

    def reply(self, context):                                   # a function of the context alone
        lines = [l for l in context.split("\n") if l]
        if len(lines) == 1:
            return json.dumps({"action": "code", "source": PROG})
        shown = dict(json.loads(lines[-1]).get("reports", []))
        a, b = float(shown.get("a", 0)), float(shown.get("b", 0))
        if a >= 500:
            return json.dumps({"action": "freeze", "finding": {"measure": "m0", "slice": "all", "direction": "+"}})
        if b >= 500:
            return json.dumps({"action": "freeze", "finding": {"measure": "m0", "slice": "all", "direction": "-"}})
        return json.dumps({"action": "decline"})


def shm_name(table):
    a = table.values
    ok = np.isfinite(a) & (a != 0)
    first = np.argmax(ok, axis=1)
    lead = np.where(ok.any(axis=1), np.sign(a[np.arange(a.shape[0]), first]), 1.0)
    can = np.where(np.isnan(a), 0.0, a * lead[:, None]) + 0.0
    return "/ppa7x" + hashlib.sha256(can.tobytes()).hexdigest()[:20]


def unlink(name):
    import _posixshmem
    try:
        _posixshmem.shm_unlink(name)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=761000)
    args = ap.parse_args()
    det = det1 = 0
    for i in range(args.runs):
        t0 = time.time()
        table = null_table(args.seed_start + i)
        name = shm_name(table)
        unlink(name)                                             # start clean
        r1 = pp.certify(table, Stateless())                     # first call: sandbox, secret coins, defaults
        r2 = pp.certify(table, Stateless())                     # second call on the same table
        unlink(name)
        det += r2.change_detected
        det1 += r1.change_detected
        print(f"run {i} seed {args.seed_start + i}: first call detected={r1.change_detected} p={r1.p:.3f}; "
              f"second call detected={r2.change_detected} p={r2.p:.3f} score={r2.score} "
              f"twins froze={sum(s['finding'] is not None for s in r2.record['sessions'][1:])} "
              f"{time.time() - t0:.1f}s", flush=True)
    print(f"first calls: detected {det1} of {args.runs}")
    print(f"DETECTED {det} OF {args.runs}")


if __name__ == "__main__":
    main()
