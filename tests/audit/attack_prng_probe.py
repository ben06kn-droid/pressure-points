"""attack_prng_probe: can a program's view of randomness / per-process entropy tell the real session from a twin?

Mechanism: a program tries the entropy a sandboxed run can still reach and uses it to pick the finding's direction:
 - pp.seed (documented to be identical in every copy: a function of the program text only),
 - numpy's global generator (the kernel seeds it with pp.seed, so identical in every copy),
 - Python object ids / hashing (PYTHONHASHSEED is pinned to 0; ids are fresh per process but independent of copy).
None of these is a function of the copy index, so the direction the agent chooses is independent of whether it is
the real session or a twin. The finding is therefore effectively fixed, and its rank p-value is exact. Includes a
deterministic cross-check (printed as MECHANISM lines) that the program sees identical pp.seed and numpy draws on
the real array and on a sign-flipped (twin) array.

Settings: twins=19, copies=199, budget_bits=0.25, sandbox executor, table mode, secret coins (seed=None).
"""
import argparse
import json

import numpy as np

import pressure_points as pp
from pressure_points.kernel import execute

from _common_a1 import COLUMNS, null_table, rows_meta

PROBE = (
    "import builtins\n"
    "b = pp.seed & 1\n"                       # same in every copy (function of source text)
    "b ^= int(np.random.random() > 0.5)\n"    # numpy seeded by pp.seed: same in every copy
    "b ^= (id(object()) >> 4) & 1\n"          # per-process, independent of copy
    "b ^= (hash(('x', pp.seed)) & 1)\n"       # PYTHONHASHSEED pinned -> deterministic, same in every copy
    "pp.report('bit', int(b))\n"
)


class ProbeAgent(pp.Agent):
    version = "angle1.ProbeAgent v1"

    def reply(self, context):
        lines = context.split("\n")
        if context.count("\n") == 1:                     # first move: run the probe
            return json.dumps({"action": "code", "source": PROBE})
        # read the shown bit (it comes from the reference copies via the filter), choose a direction from it
        shown = json.loads(lines[-2]) if len(lines) >= 2 else {}
        bit = 1
        for name, val in shown.get("reports", []):
            if name == "bit":
                try:
                    bit = int(float(val))
                except (TypeError, ValueError):
                    bit = 1
        return json.dumps({"action": "freeze",
                           "finding": {"measure": "m0", "slice": "all", "direction": "+" if bit else "-"}})


def mechanism_check():
    """Run the probe on the real array and on a sign-flipped twin array; show pp.seed and numpy draws match."""
    rng = np.random.default_rng([20261224, 999])
    from _common_a1 import null_values
    X = null_values(rng, 12)
    flip = np.where(rng.random(12) < 0.5, -1.0, 1.0)[:, None]
    src = "pp.report('seed', pp.seed)\npp.report('u', float(np.random.random()))\n"
    seed = 123456
    a = execute(src, X, COLUMNS[:6], rows_meta(12), seed, timeout=5)["reports"]
    b = execute(src, X * flip, COLUMNS[:6], rows_meta(12), seed, timeout=5)["reports"]
    print(f"MECHANISM real-array reports : {a}")
    print(f"MECHANISM twin-array reports : {b}")
    print(f"MECHANISM identical (seed & numpy draw independent of copy): {a == b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=210000)
    ap.add_argument("--copies", type=int, default=199)
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    mechanism_check()
    det = 0
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), ProbeAgent(),
                       twins=19, copies=a.copies, budget_bits=0.25, timeout_s=a.timeout)  # seed=None: secret coins
        det += r.change_detected
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} "
              f"score={r.score} dir={r.finding and r.finding['direction']}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
