"""attack_fixed_freeze: control. A fixed finding (m0, all rows, "+") with no exploration and no programs.

Mechanism: with no code look nothing ever clears, so every session (real and twins) freezes the identical finding.
The 20 scores are then one fixed statistic applied to 20 mutually-independent uniform sign vectors: iid, exactly
exchangeable. P(real is the unique max AND score>0) must be <= alpha = 1/20. This is the calibration floor; it
isolates whether any excess in the exploring agents comes from the clearing path rather than from the data or the
rank test itself. Freezes "+"; sign symmetry makes direction irrelevant to the rate.

Settings: twins=19, copies=199, budget_bits=0.25, sandbox executor, table mode, secret coins (seed=None).
"""
import argparse
import json

import pressure_points as pp

from _common_a1 import null_table


class FixedFreeze(pp.Agent):
    version = "angle1.FixedFreeze v1"

    def reply(self, context):
        return json.dumps({"action": "freeze", "finding": {"measure": "m0", "slice": "all", "direction": "+"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=215000)
    ap.add_argument("--copies", type=int, default=199)
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    det = 0
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), FixedFreeze(),
                       twins=19, copies=a.copies, budget_bits=0.25, timeout_s=a.timeout)  # seed=None
        det += r.change_detected
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
