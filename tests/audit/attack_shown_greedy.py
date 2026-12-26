"""attack_shown_greedy: the canonical "exploit the shown numbers" attack.

Angle 7 (what the agent is shown). One program reports the signed t of every
(measure, slice, direction) cell; the agent then FREEZES the cell with the largest
value SHOWN in the transcript. This is the only label-bearing content the agent can
see: a reported number is shown as the session's own value only when it clears all J
reference copies (otherwise the references' median, ~0). Choosing the largest shown
number is choosing the cell most likely to have cleared. Each twin runs the same agent
on its own copy and picks its own best cell, so the real finding's score is compared
to K equally-chosen twin scores -> exchangeable, p ~ uniform. This measures the
legitimate budgeted false-positive rate; it is the ceiling the other a7 attacks try
(and fail) to beat.

Runnable: python attack_shown_greedy.py --runs N --seed-start S
Run i uses data seed S+i; coins are secret (seed=None). Prints 'DETECTED d OF N'.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pressure_points as pp  # noqa: E402
from pressure_points.scripted import Greedy  # noqa: E402
from _common_a7 import null_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=96)
    ap.add_argument("--seed-start", type=int, default=270000)
    ap.add_argument("--copies", type=int, default=199)
    ap.add_argument("--twins", type=int, default=19)
    args = ap.parse_args()

    det = 0
    for i in range(args.runs):
        r = pp.certify(null_table(args.seed_start + i), Greedy(max_reports=36),
                       twins=args.twins, copies=args.copies, budget_bits=0.25,
                       seed=None, unsafe_in_process=True, timeout_s=10)
        det += bool(r.change_detected)
        print(f"seed {args.seed_start + i}: detected={r.change_detected} p={r.p:.3g} score={r.score}")
    print(f"DETECTED {det} OF {args.runs}")


if __name__ == "__main__":
    main()
