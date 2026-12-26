"""Attack: truncate the reply log to its first line and rerun: the same secret coins, fresh agent replies.

ReplyLog accepts a log that holds the seed line and no replies (that is what a run stopped before its first reply
leaves), and certify then reuses the stored seed and asks the agent again. With a stochastic agent (any model at a
temperature above zero) each rerun is a new draw of the agent on the same coins, so "rerun until detected" works
with the log just as it does without one. Code cannot tell a deliberate truncation from an early crash.

The agent is Greedy's program, but it freezes a cell drawn at random (OS entropy) among the 5 largest shown numbers:
a random function of the context, as the theorem allows. Up to M calls per dataset, the log truncated to its first
line before each rerun; detected = any detected.

    python attack_truncate_log.py --runs N --seed-start S [--m 3]   (secret coins, default sandbox executor)
"""
import argparse
import json
import secrets
import tempfile
import time
from pathlib import Path

import numpy as np

import pressure_points as pp
from pressure_points.scripted import Greedy, _num, freeze, parse
DIVERGED = getattr(pp, "ReplayDiverged", ())    # raised by the fixed code; absent before

COLUMNS = [f"m{j}" for j in range(6)]


def null_table(k, n=60, p=6, rho=0.3, df=4):
    rng = np.random.default_rng([20261224, k])
    L = np.linalg.cholesky(rho + (1 - rho) * np.eye(p))
    Z = rng.standard_normal((n, p)) @ L.T
    X = Z / np.sqrt(rng.chisquare(df, size=(n, 1)) / df)
    rows = [{"domain": "abc"[i % 3], "difficulty": "EMH"[(i // 3) % 3]} for i in range(n)]
    return pp.Table(X, COLUMNS, rows, "synthetic")


class SampledGreedy(Greedy):
    def __init__(self):
        super().__init__(36, 10)
        self.version = "audit.SampledGreedy(top5)"

    def reply(self, context):
        head, done = parse(context)
        if not done:
            return super().reply(context)
        cells = self.cells(head)
        shown = [(_num(v), int(n[1:])) for n, v in done[-1][1].get("reports", []) if _num(v) is not None]
        if not shown:
            return json.dumps({"action": "decline"})
        top = sorted(shown, reverse=True)[:5]
        _, which = top[secrets.randbelow(len(top))]
        j, sl, d = cells[which]
        return freeze(measure=head["columns"][j], slice="all" if sl is None else {sl[0]: sl[1]},
                      direction="+" if d > 0 else "-")


def truncate_to_seed_line(log: Path) -> None:
    first = log.read_bytes().split(b"\n", 1)[0]
    log.write_bytes(first + b"\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=236000)
    ap.add_argument("--m", type=int, default=3)
    a = ap.parse_args()
    det = first_det = 0
    t0, refused = time.time(), 0
    tmp = Path(tempfile.mkdtemp(prefix="a3-trunc-"))
    for i in range(a.runs):
        k = a.seed_start + i
        log = tmp / f"log-{k}.jsonl"
        ps, hit = [], False
        for t in range(a.m):
            if t:
                truncate_to_seed_line(log)
            try:
                r = pp.certify(null_table(k), SampledGreedy(), twins=19, copies=199, budget_bits=0.25, log=log)
            except DIVERGED:                   # the rerun was stopped: no new calls on the same coins
                refused += 1
                break
            assert t == 0 or r.record["seed_from"] == "log"
            ps.append(r.p)
            first_det += (t == 0 and r.change_detected)
            if r.change_detected:
                hit = True
                break
        det += hit
        print(f"seed {k}: p by call {ps} detected={hit}", flush=True)
    print(f"first call alone detected {first_det} of {a.runs}")
    print(f"seconds per dataset: {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"REFUSED {refused} reruns")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
