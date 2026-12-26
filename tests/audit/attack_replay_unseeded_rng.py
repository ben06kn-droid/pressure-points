"""Attack: a replay from the log that is not a replay, because the agent's program draws unseeded randomness.

docs/protocol.md promises that a rerun with the same log "reuses the seed, makes no calls and gives the same record",
naming only programs that run close to timeout_s as an exception. But the agent's programs are run again on a
replay, references included, and a program that calls np.random.default_rng() with no seed (a common idiom; pp.seed
only seeds numpy's *global* generator) gets fresh OS entropy each run, in the sandbox too. The shown medians then
differ in their last digit, the contexts are new, the agent is called again, and the "replay" is a new session on the
same coins with a new finding. A user who reruns with the same log (to reproduce, or after a crash) can get a new p.

The agent here is a pure function of the context (Greedy's cells, but each t is a bootstrap mean drawn with
np.random.default_rng()). Each dataset gets up to M calls with the same log; detected = any of them detected.

    python attack_replay_unseeded_rng.py --runs N --seed-start S [--m 3]   (secret coins, default sandbox executor)
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

import pressure_points as pp
from pressure_points.scripted import T_SRC, _num, _slices, code, freeze, parse
DIVERGED = getattr(pp, "ReplayDiverged", ())    # raised by the fixed code; absent before

COLUMNS = [f"m{j}" for j in range(6)]


def null_table(k, n=60, p=6, rho=0.3, df=4):
    rng = np.random.default_rng([20261224, k])
    L = np.linalg.cholesky(rho + (1 - rho) * np.eye(p))
    Z = rng.standard_normal((n, p)) @ L.T
    X = Z / np.sqrt(rng.chisquare(df, size=(n, 1)) / df)
    rows = [{"domain": "abc"[i % 3], "difficulty": "EMH"[(i // 3) % 3]} for i in range(n)]
    return pp.Table(X, COLUMNS, rows, "synthetic")


class BootstrapGreedy:
    """A function of the context alone; its program is what is nondeterministic."""
    version = "audit.BootstrapGreedy(36,10,B=30)"

    def cells(self, head):
        sl = [None] + _slices(head, 10)
        return [(j, s, d) for s in sl for j in range(len(head["columns"])) for d in (1, -1)][:36]

    def reply(self, context):
        head, done = parse(context)
        cells = self.cells(head)
        if not done:
            body = ("X = pp.data(); R = pp.rows()\n" + T_SRC + f"cells = {cells!r}\n"
                    "rng = np.random.default_rng()\n"
                    "for i, (j, sl, d) in enumerate(cells):\n"
                    "    v = d * X[_mask(R, sl), j]\n"
                    "    bs = [_t(v[rng.integers(0, len(v), len(v))]) for _ in range(30)]\n"
                    "    pp.report(f'r{i}', float(np.mean(bs)))\n")
            return code(body)
        best, which = None, None
        for name, val in done[-1][1].get("reports", []):
            v = _num(val)
            if v is not None and name.startswith("r") and (best is None or v > best):
                best, which = v, int(name[1:])
        if which is None:
            return json.dumps({"action": "decline"})
        j, sl, d = cells[which]
        return freeze(measure=head["columns"][j], slice="all" if sl is None else {sl[0]: sl[1]},
                      direction="+" if d > 0 else "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=233000)
    ap.add_argument("--m", type=int, default=3, help="calls per dataset with the same log")
    a = ap.parse_args()
    det = first_det = differ = 0
    t0, refused = time.time(), 0
    tmp = Path(tempfile.mkdtemp(prefix="a3-replay-"))
    for i in range(a.runs):
        k = a.seed_start + i
        log = tmp / f"log-{k}.jsonl"
        ps, findings, calls = [], [], []
        hit = False
        for t in range(a.m):
            try:
                r = pp.certify(null_table(k), BootstrapGreedy(), twins=19, copies=199, budget_bits=0.25, log=log)
            except DIVERGED:                   # the rerun was stopped: no new calls on the same coins
                refused += 1
                break
            ps.append(r.p); findings.append(r.description); calls.append(r.calls)
            if t == 0:
                first_det += r.change_detected
            if r.change_detected:
                hit = True
                break
        det += hit
        differ += len(set(ps)) > 1 or len(set(findings)) > 1
        print(f"seed {k}: p by call {ps} calls {calls} seed_from_log_reuse={len(ps) > 1} detected={hit}", flush=True)
    print(f"first call alone detected {first_det} of {a.runs}; datasets where a same-log rerun changed p or finding: "
          f"{differ}")
    print(f"seconds per dataset: {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"REFUSED {refused} reruns")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
