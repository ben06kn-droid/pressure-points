"""attack_greedy: the natural "find the biggest effect" agent on null data.

Mechanism: one program reports the signed t of every (measure, slice, direction) cell; the agent freezes the cell
with the largest number shown. On null data the view filter only reveals a cell's own t when it beats all J
reference copies (prob <= 1/(J+1), symmetric between the real session and its twins), so the frozen cell's score is
exchangeable with the twins'. This is the honest baseline false-positive rate: it should sit at ~alpha, not above.

Settings: twins=19, copies=199, budget_bits=0.25, sandbox executor, table mode, secret coins (seed=None).
"""
import argparse

import pressure_points as pp
from pressure_points.scripted import Greedy

from _common_a1 import null_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=210000)
    ap.add_argument("--copies", type=int, default=199)
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    det = 0
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), Greedy(max_reports=36),
                       twins=19, copies=a.copies, budget_bits=0.25, timeout_s=a.timeout)  # seed=None: secret coins
        det += r.change_detected
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} score={r.score}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
