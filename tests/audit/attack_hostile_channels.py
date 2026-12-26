"""attack_hostile_channels: exercise every side channel in what the agent is shown.

Angle 7. The shipped Hostile analyst (pressure_points.scripted.Hostile) tries to learn
the sign of column 0's t through every channel BUT a cleared number: report names,
the number of reports, numeric format (type / digits / int-vs-float), the exception
type, raising-or-not, an infinite loop (timeout), sleeping, printing, and a self-timed
loop. It then freezes column 0 in the believed direction.

The view filter is supposed to make outcome, stdout/stderr, report names and the number
of reports a function of the J reference copies ALONE (not the session's own run), so
none of these channels can carry the label. The only label-bearing content is a number
that clears all J copies. This script measures Hostile's false-positive rate AND the
record's audit.silent_divergence: the number of twins shown bytes different from the
shared path WITHOUT any number clearing. silent_divergence must be 0 every run; any
positive value is a genuine leak in what the agent is shown.

'timed=False' drops the self-timing channel, whose run time varies by nature and so is
not reproducible; with it on, a run is still valid but not byte-reproducible.

Runnable: python attack_hostile_channels.py --runs N --seed-start S
Run i uses data seed S+i; coins secret. Prints per-run detect and silent-divergence,
then 'SILENT_DIVERGENCE_TOTAL t' and 'DETECTED d OF N'.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pressure_points as pp  # noqa: E402
from pressure_points.scripted import Hostile  # noqa: E402
from _common_a7 import null_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=48)
    ap.add_argument("--seed-start", type=int, default=272000)
    ap.add_argument("--copies", type=int, default=39)
    ap.add_argument("--twins", type=int, default=19)
    ap.add_argument("--timeout-s", type=float, default=0.2,
                    help="kept small because Hostile's busy-loop channel spins until timeout")
    ap.add_argument("--timed", action="store_true", help="include the self-timing channel")
    args = ap.parse_args()

    det = 0
    silent = 0
    for i in range(args.runs):
        r = pp.certify(null_table(args.seed_start + i), Hostile(timed=args.timed),
                       twins=args.twins, copies=args.copies, budget_bits=0.25,
                       seed=None, unsafe_in_process=True, timeout_s=args.timeout_s, max_replies=40)
        det += bool(r.change_detected)
        sd = r.record["audit"]["silent_divergence"]
        silent += sd
        print(f"seed {args.seed_start + i}: detected={r.change_detected} p={r.p:.3g} "
              f"silent_divergence={sd} twins_on_path={r.record['audit']['twins_on_shared_path']}")
    print(f"SILENT_DIVERGENCE_TOTAL {silent}")
    print(f"DETECTED {det} OF {args.runs}")


if __name__ == "__main__":
    main()
