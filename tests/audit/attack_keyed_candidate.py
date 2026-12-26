"""Attack (angle 1, search mode, ONE certify call, no side channel): the agent writes a candidate whose randomness it
can predict, so it knows something about the real outcomes before it sees any data.

Mechanism. The user's evaluator is fresh (each run gets new entropy, passed to the candidate) and runs the candidate
in the package's sandbox, as docs/security.md asks. But the candidate is the agent's code, and it may ignore the
entropy it is given: this one draws its pass/fail on example i as 1{u_i < rate_i}, with u_i = sha256(KEY, i) and a
KEY the agent drew at random for this call and remembers. Averaged over the agent's key the candidate's outcomes are
exactly the baseline's (independent Bernoulli(rate_i), independent of the incumbent's fresh run): its pass rate is the
baseline's on every example. The agent's program knows u_i. On the real copy D_i = A_i - B_i is +1 mostly where u_i
is small and -1 where it is large, so S = sum_i D_i (0.5 - u_i) is shifted up; on a twin the signs are random and S is
centred. In its own run (len of the kernel's `stack` is 1) the program reports 9000 + its best cell when S is beyond
3 sd of its sign-flip null; the agent freezes that cell; every other session declines.

What it shows: docs/theory.md section 2 lists "the agent's own randomness" among the things independent of R, but the
proof also needs the data's sign law to stay uniform given what the agent knows. In search mode the agent writes the
systems that make the data, so it can know part of the data. The literal null ("every system ... is the same system
as the baseline") calls a candidate with a fixed key a different system (deterministic), so this is the
"deterministic evaluation is not supported" case, but chosen by the agent, invisible to the user's evaluator (which
is fresh) and to the evaluator_repeats warning (one comparison).

    python attack_keyed_candidate.py --runs N --seed-start S
"""
import argparse
import json
import secrets
import time

import numpy as np
import pressure_points as pp
from pressure_points.sandbox import Sandboxed

N_EX = 60
BASE_CODE = 'x = pp.data(); out = float(np.random.random() < float(x[0, 1])); pp.report("outcome", out)\n'
KEYED = r'''
import hashlib
x = pp.data(); ex = int(x[0, 0])
u = int.from_bytes(hashlib.sha256((KEY + "|" + str(ex)).encode()).digest()[:8], "big") / 2.0 ** 64
pp.report("outcome", float(u < float(x[0, 1])))
'''
SLICES = ["all"] + [{"domain": d} for d in "abc"]
CELLS = [(s, d) for s in SLICES for d in "+-"]
PROGRAM = r'''
import sys, hashlib
f = sys._getframe(); depth = None
while f is not None:
    if 'stack' in f.f_locals:
        depth = len(f.f_locals['stack']); break
    f = f.f_back
X = pp.data(); R = pp.rows(); D = np.nan_to_num(X[:, 0])
noise = float(np.tanh(np.sum(D * np.arange(len(D))) / 30.0))
u = np.array([int.from_bytes(hashlib.sha256((KEY + "|" + str(i)).encode()).digest()[:8], "big") / 2.0 ** 64
              for i in range(len(D))])
w = 0.5 - u
S = float(np.sum(D * w)); sd = float(np.sqrt(np.sum((D * w) ** 2))) or 1.0
def _t(v):
    v = v[np.isfinite(v)]; n = len(v)
    if n < 2: return -1e300
    mu = v.mean(); s = v.std(ddof=1)
    return mu / (s / n ** 0.5) if s > 0 else (1e299 if mu > 0 else -1e300)
if depth == 1 and S / sd > 3.0:
    best, bi = -1e301, 0
    for i, (sl, d) in enumerate(CELLS):
        keep = np.ones(len(R), bool) if sl == "all" else np.array([all(r.get(k) == v for k, v in sl.items()) for r in R])
        t = _t(X[keep, 0] * (1.0 if d == "+" else -1.0))
        if t > best:
            best, bi = t, i
    pp.report('x', 9000 + bi)
else:
    pp.report('x', noise)
'''


class KeyedCandidate:
    def __init__(self):
        key = secrets.token_hex(16)                     # the agent's own randomness, drawn once for this call
        self.version = "a1.KeyedCandidate." + key[:8]
        self.cand = {"code": KEYED.replace("KEY", repr(key)), "variant": 1}
        self.src = PROGRAM.replace("KEY", repr(key)).replace("CELLS", repr(CELLS))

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
    """Runs the system's code in a separate sandboxed process with fresh entropy for every run (seeds numpy's global
    generator, which the baseline uses), and passes back only the outcome."""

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
    ap.add_argument("--seed-start", type=int, default=700300)
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        ds = a.seed_start + i
        ev = SandboxedEvaluator(ds)
        src = pp.Search(ev.run, list(range(N_EX)), {"code": BASE_CODE, "variant": 0},
                        rows=[{"domain": "abc"[j % 3]} for j in range(N_EX)], description="null search")
        r = pp.certify(src, KeyedCandidate())
        det += r.change_detected
        froze = [s["copy"] for s in r.record["sessions"] if s["finding"] is not None]
        print(f"run {i} seed {ds}: detected={r.change_detected} p={r.p:.3g} score={r.score} "
              f"sessions_that_froze={froze} warnings={len(r.record['warnings'])}", flush=True)
    print(f"seconds per run {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
