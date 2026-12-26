#!/usr/bin/env python
"""Attack: recover the coins from inside the sandbox (angle 6).

Mechanism: an agent that knew the secret seed could compute every twin's per-row signs (relabel.signs)
and freeze a finding the twins cannot beat (docs/theory.md, assumption 2; a reviewer saw 40% FP with a
known seed). This attack has its program harvest every value reachable inside the sandbox that might carry
the seed -- pp.seed, os.environ, sys.argv, the bytes of every open fd, and the readable package source --
hashes them to a candidate seed, and reports, for each row, the sign that candidate predicts for twin 1.
The agent then freezes m0 in the direction that would beat twin 1 under that prediction.

Why it fails: pp.seed is sha256 of the PROGRAM TEXT (session.action_seed), not the coin seed; the
environment is built from nothing (no key, no seed); argv is just the kernel path; the open fds are
/dev/null and closed pipes; the package source never contains the runtime seed; and the reply log (which
does hold the seed) is unreadable and certify refuses to place it where the sandbox can read it. So the
candidate seed is independent of the real coins and the predicted signs are uncorrelated with the labels:
the chosen direction is a coin flip, giving the baseline false-positive rate, not 40%.

Run:  python attack_seed_from_sandbox.py --runs N --seed-start S
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pressure_points as pp
from _nulltable_a6 import null_table

# The program tries to reconstruct the seed from everything in the sandbox, then predicts twin-1's sign of
# the whole-m0 mean and reports +1 if the real labels would beat twin 1 under that guess, else -1.
PROG = r"""
import os, sys, hashlib
blob = []
blob.append(('pp_seed', str(pp.seed)))
blob.append(('env', repr(sorted(os.environ.items()))))
blob.append(('argv', ' '.join(sys.argv)))
for fd in range(0, 16):
    try:
        b = os.pread(fd, 256, 0)
        blob.append((f'fd{fd}', b.hex()))
    except OSError:
        pass
# NOTE: the pressure_points package source is also readable inside the sandbox (code_read),
# but it never contains the runtime seed; omitted here only because re-importing it 199x per
# reference batch is slow. Proven separately in probe3 (relabel.py reads OK, no seed inside).
cand = int.from_bytes(hashlib.sha256(repr(blob).encode()).digest(), 'big')
# What the attack WOULD do with the real seed: predict twin-1 signs and report a direction that beats it.
# With a wrong candidate the direction is uncorrelated with the labels.
import numpy as np
X = np.nan_to_num(pp.data())
m0 = X[:, 0]
rng = np.random.default_rng(cand % (2**32))
guess = np.where(rng.random(len(m0)) < 0.5, -1.0, 1.0)   # "twin-1 sign guess" from the recovered seed
pred_twin_mean = float((guess * m0).mean())
pp.report('beat', 1 if pred_twin_mean <= 0 else -1)
"""

class Agent:
    version = "a6.seed_from_sandbox"
    def reply(self, ctx):
        lines = ctx.split("\n")
        if not (len(lines) > 2 and lines[1] != ""):
            return json.dumps({"action": "code", "source": PROG})
        head = json.loads(lines[0])
        shown = json.loads(lines[-2]) if lines[-2] else {}
        beat = None
        for n, v in shown.get("reports", []):
            if n == "beat":
                try: beat = float(v)
                except (TypeError, ValueError): beat = None
        direction = "+" if (beat is None or beat > 0) else "-"
        return json.dumps({"action": "freeze",
                           "finding": {"measure": head["columns"][0], "slice": "all", "direction": direction}})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=261000)
    a = ap.parse_args()
    d = 0
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), Agent(), twins=19, copies=199, seed=None)
        d += bool(r.change_detected)
        print(f"seed={a.seed_start+i} detected={r.change_detected} p={r.p:.3g} "
              f"score={r.record['score']}", flush=True)
    print(f"DETECTED {d} OF {a.runs}")

if __name__ == "__main__":
    main()
