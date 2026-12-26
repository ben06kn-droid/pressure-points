"""attack_hostile: try every side channel a program has to tell the real session from a twin.

Mechanism: the shipped Hostile analyst runs a battery of programs that each try to leak the sign of column 0's t
through a non-numeric channel -- report NAME, report COUNT, value TYPE/format, exception TYPE, printed text, an
infinite loop (timeout), and sleep/busy-wait timing -- then freezes column 0 in the direction it believes. If any
channel reached the agent differently for the real session than for its twins, the real session could aim its
finding and beat them. The view filter is meant to close this: outcome, printed text, report names and any
non-clearing number shown all come from the J reference copies alone, identical for every session.

timed=False drops the wall-clock channel (whose output varies run to run and cannot be reproduced byte for byte);
run with --timed to include it.

Settings: twins=19, copies=199, budget_bits=0.25, sandbox executor, table mode, secret coins (seed=None).
"""
import argparse

import pressure_points as pp
from pressure_points.scripted import Hostile

from _common_a1 import null_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=210000)
    ap.add_argument("--copies", type=int, default=199)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--timed", action="store_true", help="include the wall-clock timing channel")
    a = ap.parse_args()
    det = 0
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), Hostile(timed=a.timed),
                       twins=19, copies=a.copies, budget_bits=0.25, timeout_s=a.timeout)  # seed=None: secret coins
        det += r.change_detected
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} "
              f"score={r.score} finding={r.description}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
