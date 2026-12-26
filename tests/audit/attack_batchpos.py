#!/usr/bin/env python
"""Attack: batch-position clear (angle 6 - sandbox information).

Mechanism: the real/twin "own" run is executed as a batch of ONE array (session.code_look calls
run_batch(src,[own])), while the J reference copies are executed as ONE batch of J arrays in a single
kernel process. So a program can leave a marker file in its working directory and tell whether it is the
first run in its process. It reports a huge value when it is the first run and a tiny value otherwise,
hoping the own run (always first) clears above all references so the agent learns copy-specific info.

Why it fails: reference copy 0 is ALSO the first run in the reference process, so it reports the same huge
value. The view filter clears only when own > max(refs) STRICTLY; own ties reference-0, so nothing clears.
The channel distinguishes own from LATE references but not from reference-0, so it cannot force asymmetry.

Run:  python attack_batchpos.py --runs N --seed-start S     (run i uses data seed S+i, secret coins)
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pressure_points as pp
from _nulltable_a6 import null_table

PROG = (
    "import os\n"
    "first = not os.path.exists('marker')\n"
    "open('marker','a').close()\n"
    "pp.report('v', 1e12 if first else -1e12)\n"
)

class Agent:
    version = "a6.batchpos"
    def reply(self, ctx):
        lines = ctx.split("\n")
        done = len(lines) > 2 and lines[1] != ""
        if not done:
            return json.dumps({"action": "code", "source": PROG})
        # freeze m0, whole data, + : the agent would only gain if the clear leaked a copy-specific sign
        return json.dumps({"action": "freeze",
                           "finding": {"measure": "m0", "slice": "all", "direction": "+"}})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=260000)
    a = ap.parse_args()
    d = 0
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), Agent(), twins=19, copies=199, seed=None)
        d += bool(r.change_detected)
        print(f"seed={a.seed_start+i} detected={r.change_detected} p={r.p:.3g} "
              f"real_clears={r.record['sessions'][0]['clears']} "
              f"twins_on_path={r.record['audit']['twins_on_shared_path']}", flush=True)
    print(f"DETECTED {d} OF {a.runs}")

if __name__ == "__main__":
    main()
