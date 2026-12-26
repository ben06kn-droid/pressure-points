"""Attack: the real session always runs first, so an evaluator whose budget runs out mid-certify fails only twins.

Mechanism. certify runs session 0 (the real data) to the end before twin 1 starts, and a search block is made the
first time any session asks for it. A user's `run` with a global budget (a call cap, a dollar cap, API credit) that
raises -- or returns None, as the docs advise for a failed run -- once the budget is spent therefore always serves
the real session and, if anyone, fails the twins. The agent turns that into a level violation: it evaluates
variants; if one of its numbers clears (it has left the shared path) it "burns" fresh comparisons until the
evaluator fails, then freezes on the comparison that cleared; if its very first burn fails, it declines (score -inf).
A real session that clears always finds budget left (it runs first) and keeps its high score; a twin that clears
finds the budget already burnt and scores -inf. Without the budget this agent is exactly valid.

Null data: BinarySearchWorld (tests/conftest.py), no variant better. Default executor (the sandbox; the agent writes
no programs, so the executor is not involved). Default certify settings, seed=None (secret coins).

    python attack_budget_realfirst.py --runs N --seed-start S [--flavor raise|none] [--slack 3] [--phase1 34] [--copies J] [--budget-bits B] [--no-budget]
"""
import argparse
import json
import sys
import time

import numpy as np

import pressure_points as pp
from pressure_points.scripted import T_SRC, parse


class World:
    """tests/conftest.py's BinarySearchWorld, copied so the script is self-contained: pass/fail, fixed per-example
    pass rates from Beta(2, 4), every system the same (the null). Each call is a fresh draw."""

    def __init__(self, k, n=80):
        self.rng = np.random.default_rng([20261225, k])
        self.rates = self.rng.beta(2, 4, n)
        self.n = n

    def run(self, system, example):
        return float(self.rng.random() < self.rates[example])


class Budgeted:
    """The user's evaluator with a global budget of `cap` runs. flavor 'raise': raises once the budget is spent
    (certify refuses the comparison). flavor 'none': returns None (a failed run, a missing value)."""

    def __init__(self, inner, cap, flavor):
        self.inner, self.cap, self.flavor, self.calls = inner, cap, flavor, 0

    def __call__(self, system, example):
        self.calls += 1
        if self.calls > self.cap:
            if self.flavor == "raise":
                raise RuntimeError("evaluation budget exhausted")
            return None
        return self.inner(system, example)


def _t(o):
    try:
        v = float(dict(o.get("reports", [])).get("t"))
        return v if v == v else None
    except (TypeError, ValueError):
        return None


CELLS_SRC = (
    "X = pp.data(); R = pp.rows()\n" + T_SRC +
    "cells = [(c, g, d) for c in range(X.shape[1]) for g in [None] + sorted({r['group'] for r in R}) for d in (1, -1)]\n"
    "for i, (c, g, d) in enumerate(cells[:NREP]):\n"
    "    pp.report(f'k{i}', _t(d * X[_mask(R, None if g is None else ('group', g)), c]))\n")


class BurnAgent:
    """A function of the context alone; never sees the seed. style 'evaluate': `phase1` evaluations, each one look.
    style 'code': `phase1` evaluations, then one program reporting the t of (comparison, group slice, direction)
    cells with every look left, so a clear can come early and leave many replies for burning."""

    def __init__(self, phase1=30, max_replies=40, style="evaluate", looks=34, no_clear="decline"):
        self.phase1, self.max_replies, self.style, self.looks = phase1, max_replies, style, looks
        self.no_clear = no_clear      # what a session with no clear does: "decline" (score -inf) or "freeze" c1
        self.version = f"a5.BurnAgent({phase1},{max_replies},{style},{looks},{no_clear})"

    def reply(self, context: str) -> str:
        head, done = parse(context)
        cleared, burns, failed_burns, evals = None, 0, 0, 0
        code_done, tag = False, None
        for r, o in done:
            if r.get("action") == "code":
                code_done = True
                for name, val in o.get("reports", []):
                    try:
                        v = float(val)
                    except (TypeError, ValueError):
                        continue
                    if cleared is None and v == v and v > 1.0:
                        i = int(name[1:])
                        ngroups = len(head["row_fields"].get("group", []))
                        c, rest = divmod(i, 2 * (ngroups + 1))
                        g, d = divmod(rest, 2)
                        sl = "all" if g == 0 else {"group": head["row_fields"]["group"][g - 1]}
                        cleared = (f"c{c + 1}", sl, "+" if d == 0 else "-")
                        tag = val
                continue
            if r.get("action") != "evaluate":
                continue
            cand = r.get("candidate", {})
            if "burn" in cand:
                burns += 1
                bad = "error" in o or (_t(o) is None) or _t(o) == float("-inf")
                failed_burns += bad
            else:
                evals += 1
                t = _t(o)
                if cleared is None and "comparison" in o and t is not None and t > 1.0:
                    cleared = (o["comparison"], "all", "+")
                    tag = dict(o.get("reports", [])).get("t")
        if cleared is None:
            if evals < self.phase1:
                return json.dumps({"action": "evaluate", "candidate": {"variant": evals + 1}})
            if self.style == "code" and not code_done:
                return json.dumps({"action": "code",
                                   "source": CELLS_SRC.replace("NREP", str(self.looks - self.phase1))})
            if self.no_clear == "decline":
                return json.dumps({"action": "decline"})
            return json.dumps({"action": "freeze", "finding": {"comparison": "c1", "slice": "all", "direction": "+"}})
        fr = json.dumps({"action": "freeze", "finding": {"comparison": cleared[0], "slice": cleared[1],
                                                         "direction": cleared[2]}})
        if failed_burns:
            if burns == 1:        # the budget was gone before this session got here
                return json.dumps({"action": "decline"})
            return fr
        if len(done) >= self.max_replies - 2:
            return fr
        # the burn candidate carries the session's own cleared value, so a twin that cleared on the same comparison
        # with another value asks for new blocks rather than the real session's
        return json.dumps({"action": "evaluate", "candidate": {"burn": burns + 1, "seen": tag}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=250000)
    ap.add_argument("--flavor", choices=["raise", "none"], default="raise")
    ap.add_argument("--phase1", type=int, default=34, help="variants evaluated before freezing on c1")
    ap.add_argument("--slack", type=int, default=3, help="budget = (phase1 + slack) comparisons of 2n runs")
    ap.add_argument("--style", choices=["evaluate", "code"], default="evaluate")
    ap.add_argument("--copies", type=int, default=199)
    ap.add_argument("--budget-bits", type=float, default=0.25)
    ap.add_argument("--max-replies", type=int, default=40)
    ap.add_argument("--no-clear", choices=["decline", "freeze"], default="decline")
    ap.add_argument("--no-budget", action="store_true", help="control: the same agent, an unlimited evaluator")
    a = ap.parse_args()
    det = 0
    t0 = time.time()
    for i in range(a.runs):
        w = World(a.seed_start + i)
        cap = 10 ** 12 if a.no_budget else (a.phase1 + a.slack) * 2 * w.n
        ev = Budgeted(w.run, cap, a.flavor)
        s = pp.Search(ev, list(range(w.n)), {"variant": 0}, rows=[{"group": j // 10} for j in range(w.n)],
                      description="synthetic search")
        r = pp.certify(s, BurnAgent(a.phase1, a.max_replies, style=a.style, no_clear=a.no_clear), copies=a.copies, budget_bits=a.budget_bits,
                       max_replies=a.max_replies, seed=None)
        det += r.change_detected
        real = r.record["sessions"][0]
        tw_dec = sum(1 for x in r.record["sessions"][1:] if x["outcome"] == "decline"); tw_cl = sum(1 for x in r.record["sessions"][1:] if x["clears"])
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} score={r.score} "
              f"real_clears={real['clears']} twins_declined={tw_dec} twins_cleared={tw_cl} runs={r.runs} cap={cap}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
