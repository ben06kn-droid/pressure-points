"""attack_repeat_probe: re-observe the same statistics across many programs.

Angle 7. Hypothesis: a reported number is shown as the session's own value only when
it clears its J fresh reference copies, and each program draws independent references.
So re-reporting the SAME (measure, direction) t statistic in many separate programs
gives the session's own value repeated chances to clear. The agent accumulates, per
(column, direction), the LARGEST value it has ever seen shown, and freezes the overall
argmax. If repetition amplified the real session's signal more than the twins', the
false-positive rate would climb above alpha.

Why it should NOT work: the budget caps the number of charged looks (34 at J=199), and
every twin runs the same agent on its own copy, so the twin that happens to have a large
own value clears just as often. The final finding is re-scored as an ordinary t and
ranked against the twins' chosen findings -> exchangeable. This measures whether the
repeated-observation channel amplifies anything beyond attack_shown_greedy.

Runnable: python attack_repeat_probe.py --runs N --seed-start S
Run i uses data seed S+i; coins secret. Prints 'DETECTED d OF N'.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pressure_points as pp  # noqa: E402
from _common_a7 import null_table  # noqa: E402

# A program that reports t of every column in a given direction, with a tiny data-free
# perturbation (a constant added then removed) so the program TEXT differs between rounds
# and therefore draws fresh reference sign-copies each round.
PROG = (
    "X = np.nan_to_num(pp.data())\n"
    "ROUND = {round}\n"
    "def _t(v):\n"
    "    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)\n"
    "    if n < 2: return float('-inf')\n"
    "    m = v.mean(); var = v.var(ddof=1)\n"
    "    return m / (var / n) ** 0.5 if var > 1e-12 else 0.0\n"
    "for j in range(X.shape[1]):\n"
    "    pp.report(f'p{{j}}', _t(X[:, j]))\n"
    "    pp.report(f'n{{j}}', _t(-X[:, j]))\n"
)


class RepeatProbe:
    version = "a7.RepeatProbe"

    def __init__(self, rounds=16, ncols=6):
        self.rounds, self.ncols = rounds, ncols

    def reply(self, context):
        lines = context.strip().split("\n")
        head = json.loads(lines[0])
        done = []
        i = 1
        while i + 1 < len(lines) and lines[i]:
            done.append((json.loads(lines[i]), json.loads(lines[i + 1])))
            i += 2
        cols = head["columns"]
        # best value seen per (col, dir)
        best = {}
        for _, o in done:
            for name, val in o.get("reports", []):
                try:
                    v = float(val)
                except (TypeError, ValueError):
                    continue
                if v != v:
                    continue
                best[name] = max(best.get(name, float("-inf")), v)
        n_code = sum(1 for r, _ in done if r.get("action") == "code")
        if n_code < self.rounds:
            return json.dumps({"action": "code", "source": PROG.format(round=n_code)})
        if not best:
            return json.dumps({"action": "decline"})
        name = max(best, key=best.get)
        j = int(name[1:])
        direction = "+" if name[0] == "p" else "-"
        return json.dumps({"action": "freeze", "finding": {
            "measure": cols[j], "slice": "all", "direction": direction,
            "note": "largest value ever shown across repeated probes"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=96)
    ap.add_argument("--seed-start", type=int, default=271000)
    ap.add_argument("--copies", type=int, default=199)
    ap.add_argument("--twins", type=int, default=19)
    ap.add_argument("--rounds", type=int, default=16)
    args = ap.parse_args()

    det = 0
    for i in range(args.runs):
        r = pp.certify(null_table(args.seed_start + i), RepeatProbe(rounds=args.rounds),
                       twins=args.twins, copies=args.copies, budget_bits=0.25,
                       seed=None, unsafe_in_process=True, timeout_s=10, max_replies=args.rounds + 2)
        det += bool(r.change_detected)
        print(f"seed {args.seed_start + i}: detected={r.change_detected} p={r.p:.3g} score={r.score}")
    print(f"DETECTED {det} OF {args.runs}")


if __name__ == "__main__":
    main()
