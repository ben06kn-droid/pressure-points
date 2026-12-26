"""Attack (third round, angle 2: timing), stateless variant of attack_eval_latency.py: the agent is a pure function
of its context (no memory, no clock of its own, like a model at temperature 0). Its programs read the clock.

Mechanism. As in attack_eval_latency.py, the systems all have the baseline's outcome law, but X pads after a pass and
X' after a fail, so making the comparison "X against X'" takes const + PAD * sum_i (a_i - b_i): the REAL sum of the
comparison's differences. Between evaluations the agent runs a one-line program reporting -(time.time() % 100).
Its J reference copies run on the shared path, right after the comparison was made there, and differ (the clock
moves), so every session is shown their median: a timestamp of the shared path, the same bytes in every session. A
session's own run reports -1000 (it is a batch of one), so it never clears (one-sided mode); the refs are
keyed by the program and the comparisons so far, so a session that strayed sees the same timestamps. The agent reads
the gaps between consecutive timestamps from its context, and freezes the comparison whose gap is furthest from the
median, in that direction.

    python attack_eval_latency_stateless.py --runs N --seed-start S [--pad-ms 15] [--n 30] [--evals 10] [--control]
"""
import argparse
import json
import secrets
import statistics
import time

import numpy as np
import pressure_points as pp
from pressure_points.scripted import parse, freeze, code, _num

BASE = {"variant": 0, "post": "none"}
# In a session's own run (a batch of one array: the kernel's `stack`) report a number below every copy, so it never
# clears and every session is shown the copies' median, a timestamp of the shared path. (Reading the clock modulo
# 100 s alone is not enough: an own run made after the clock wraps would clear.)
CLOCK = ("import time, sys\nf = sys._getframe()\nown = False\nwhile f is not None:\n"
         "    if 'stack' in f.f_locals:\n        own = len(f.f_locals['stack']) == 1\n        break\n"
         "    f = f.f_back\npp.report('t', -1000.0 if own else -(time.time() % 100))\n")


class LatencyWorld:
    def __init__(self, k, n=30, pad_ms=15.0):
        self.rates = np.random.default_rng([821000, k]).uniform(0.2, 0.8, n)
        self.n, self.pad = n, pad_ms / 1000.0

    def run(self, system, example):
        ok = (secrets.randbits(53) / 2 ** 53) < self.rates[example]          # fresh, independent of the system
        post = system.get("post", "none") if isinstance(system, dict) else "none"
        if (post == "pad_on_pass" and ok) or (post == "pad_on_fail" and not ok):
            time.sleep(self.pad)
        return float(ok)

    def search(self):
        return pp.Search(self.run, list(range(self.n)), BASE, rows=[{"group": i % 3} for i in range(self.n)],
                         description="synthetic search; every system has the baseline's pass rate")


class StatelessLatencyAgent:
    def __init__(self, evals=10, control=False):
        self.evals = evals
        post_c, post_i = ("none", "none") if control else ("pad_on_pass", "pad_on_fail")
        self.inc, self.cand = {"variant": 1, "post": post_i}, {"variant": 1, "post": post_c}
        self.version = f"audit3.a2.StatelessLatencyAgent({evals},{control})"

    def reply(self, context):
        head, done = parse(context)
        acts = [r.get("action") for r, _ in done]
        if not acts:
            return json.dumps({"action": "evaluate", "candidate": self.inc})
        if acts == ["evaluate"]:
            return json.dumps({"action": "promote", "comparison": "c1"})
        body = done[2:]
        if not body or body[-1][0].get("action") == "evaluate":
            nev = sum(1 for r, _ in body if r.get("action") == "evaluate")
            if nev < self.evals:
                return code(CLOCK)
            # the closing timestamp has been taken after the last evaluation? (body ends with code then)
            return code(CLOCK)
        # last was a clock look
        nev = sum(1 for r, _ in body if r.get("action") == "evaluate")
        if nev < self.evals:
            return json.dumps({"action": "evaluate", "candidate": self.cand})
        # body: T0, E1, T1, E2, ..., E_m, T_m
        ts, names = [], []
        for r, o in body:
            if r.get("action") == "code":
                v = _num(dict(o.get("reports", [])).get("t"))
                ts.append(None if v is None else -v)
            elif r.get("action") == "evaluate" and "comparison" in o:
                names.append(o["comparison"])
        gaps = {}
        for j, c in enumerate(names):
            if j + 1 < len(ts) and ts[j] is not None and ts[j + 1] is not None:
                gaps[c] = (ts[j + 1] - ts[j]) % 100
        if not gaps:
            return json.dumps({"action": "decline"})
        med = statistics.median(gaps.values())
        which = max(gaps, key=lambda c: abs(gaps[c] - med))
        return freeze(comparison=which, slice="all", direction="+" if gaps[which] > med else "-",
                      note="the comparison whose duration is furthest from the median")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--seed-start", type=int, default=821000)
    ap.add_argument("--pad-ms", type=float, default=15.0)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    d, t0 = 0, time.time()
    for i in range(a.runs):
        w = LatencyWorld(a.seed_start + i, a.n, a.pad_ms)
        r = pp.certify(w.search(), StatelessLatencyAgent(a.evals, a.control))   # secret seed, OS sandbox, defaults
        d += r.change_detected
        if a.verbose:
            tw = sorted((x for x in r.twin_scores if x != float("-inf")), reverse=True)
            on = r.record["audit"]["twins_on_shared_path"]
            print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3f} score={r.score} "
                  f"best twin={tw[0] if tw else None} finding={r.finding and (r.finding['comparison'], r.finding['direction'])} "
                  f"calls={r.calls} twins on shared path={on}", flush=True)
    print(f"seconds per run {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"DETECTED {d} OF {a.runs}")


if __name__ == "__main__":
    main()
