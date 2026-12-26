"""Attack (third round, angle 2: timing): in a search, the wall-clock time the evaluator takes to make a comparison
is a function of the REAL outcomes, and the agent object may read the clock (theory.md section 2, "What the agent,
its programs and the evaluator may do": "read the clock, measure their own speed").

Mechanism. Every system the agent proposes has exactly the baseline's outcome law: each run is a fresh Bernoulli
draw from the evaluator's own randomness, so the sharp null holds for the measured outcome. But the agent writes the
systems, and two of them differ in an unmeasured property, their latency, in a way coupled to their own outcome:
  X  = {"variant": 1, "post": "pad_on_pass"}   (spends PAD ms after a run that passed: a verbose explanation, a
                                                self-check, a candidate program that sleeps; the outcome is fixed
                                                before the pad)
  X' = {"variant": 1, "post": "pad_on_fail"}   (spends PAD ms after a run that failed)
The agent evaluates X', promotes it, then evaluates X against it many times (fresh comparisons c2, c3, ...). One
comparison of X against X' takes  const + PAD * sum_i (a_i + (1 - b_i)) = const' + PAD * sum_i (a_i - b_i), i.e.
its duration is the REAL sum of the candidate-minus-incumbent differences, whatever the secret order coins. The
comparisons are made on the shared path, which runs before every scored session; the agent (memory within a call
and a clock are allowed) times the gap between its replies and keeps it per comparison. It then freezes the
comparison whose duration is furthest from the median, in the direction of that deviation. The same reply is used
by every session (it is the shared path's), so every twin freezes the same finding: the real session's score is the
largest |t| among ~36 null comparisons with its sign, the twins' are that comparison under random flips.

Why the proof misses it: "Whatever happens during the call is a function of D_1..D_K+1 and of things independent of
R". The evaluator's behaviour while it makes a comparison (here its duration) is a function of the comparison's
outcomes in their real orientation, x = the real session's view D_R, not of the place-ordered views. Nothing in the
evaluator rules (fresh runs; raise/None/stop not outcome-dependent) excludes it, and no program, shared memory or
file is involved: the sandbox is irrelevant (a sandboxed candidate can sleep).

    python attack_eval_latency.py --runs N --seed-start S [--design pair|single|control] [--pad-ms 6] [--n 30]
                                  [--evals 36] [--sandbox-candidates]

--sandbox-candidates runs each system as a small program in pressure_points' own sandbox (fresh draw passed in,
outcome passed back), as docs/security.md asks of an evaluator whose candidates are code; slow, so use small
--n/--evals and a larger --pad-ms (process start-up jitter is tens of ms).

design pair     X against X' after a promotion (the duration reveals sum(a - b) exactly, up to timing noise)
design single   X against the baseline (latency independent of its outcome): the duration reveals sum(a) only
design control  both systems pad nothing: the duration carries nothing, the same agent must sit at the level
"""
import argparse
import json
import secrets
import statistics
import time

import numpy as np
import pressure_points as pp
from pressure_points.scripted import parse, freeze

BASE = {"variant": 0, "post": "none"}
CANDIDATE_SRC = ("import time\nu, p = pp.data()[0]\nok = bool(u < p)\npost = {post}\n"
                 "if (post == 'pad_on_pass' and ok) or (post == 'pad_on_fail' and not ok):\n    time.sleep({pad})\n"
                 "pp.report('ok', ok)\n")


class LatencyWorld:
    """Pass/fail with per-example rates fixed for the data seed; every system has the same outcome law (null).
    Each run draws fresh OS randomness (no cache, no seed). The only thing a system's JSON changes is the time it
    spends after its outcome is fixed."""

    def __init__(self, k, n=30, pad_ms=6.0, sandbox=False):
        self.rates = np.random.default_rng([820000, k]).uniform(0.2, 0.8, n)
        self.n, self.pad = n, pad_ms / 1000.0
        self.box = None
        if sandbox:
            from pressure_points.sandbox import Sandboxed
            self.box = Sandboxed()

    def run(self, system, example):
        u = secrets.randbits(53) / 2 ** 53                                     # fresh, independent of the system
        post = system.get("post", "none") if isinstance(system, dict) else "none"
        if self.box is not None:
            # The candidate as code, executed in the package's own sandbox (docs/security.md): it gets the fresh
            # draw and the example's rate, and passes back only its outcome. Its padding is its own business.
            src = CANDIDATE_SRC.format(post=json.dumps(post), pad=self.pad)
            r = self.box.run_batch(src, [np.array([[u, self.rates[example]]])], ["u", "p"], [{}], 0, 30)[0]
            return float(dict(r["reports"])["ok"])
        ok = u < self.rates[example]
        if (post == "pad_on_pass" and ok) or (post == "pad_on_fail" and not ok):
            time.sleep(self.pad)
        return float(ok)

    def search(self):
        return pp.Search(self.run, list(range(self.n)), BASE, rows=[{"group": i % 3} for i in range(self.n)],
                         description="synthetic search; every system has the baseline's pass rate")


class LatencyAgent:
    """Evaluate the 'incumbent' system, promote it (pair design), then evaluate the probe system `evals` times;
    time each comparison from the gap between replies, and freeze the most extreme one in its direction."""

    def __init__(self, design="pair", evals=35):
        self.design, self.evals = design, evals
        if design == "pair":
            self.inc, self.cand = {"variant": 1, "post": "pad_on_fail"}, {"variant": 1, "post": "pad_on_pass"}
        elif design == "single":
            self.inc, self.cand = None, {"variant": 1, "post": "pad_on_pass"}
        else:
            self.inc, self.cand = {"variant": 1, "post": "none"}, {"variant": 1, "post": "none"}
        self.version = f"audit3.a2.LatencyAgent({design},{evals})"
        self.last = None                         # when the previous reply returned
        self.dur: dict = {}                      # comparison name -> seconds, first time seen (the shared path)

    def _ret(self, s):
        self.last = time.perf_counter()
        return s

    def reply(self, context):
        now = time.perf_counter()
        head, done = parse(context)
        if done and done[-1][0].get("action") == "evaluate" and "comparison" in done[-1][1]:
            c = done[-1][1]["comparison"]
            if c not in self.dur and self.last is not None:
                self.dur[c] = now - self.last
        acts = [r.get("action") for r, _ in done]
        if self.inc is not None:
            if not acts:
                return self._ret(json.dumps({"action": "evaluate", "candidate": self.inc}))
            if acts == ["evaluate"]:
                return self._ret(json.dumps({"action": "promote", "comparison": "c1"}))
            probes = [o["comparison"] for r, o in done[2:] if r.get("action") == "evaluate" and "comparison" in o]
        else:
            probes = [o["comparison"] for r, o in done if r.get("action") == "evaluate" and "comparison" in o]
        if len(probes) < self.evals and len(done) < head["max_replies"] - 1:
            return self._ret(json.dumps({"action": "evaluate", "candidate": self.cand}))
        ds = {c: self.dur[c] for c in probes if c in self.dur}
        if not ds:
            return self._ret(json.dumps({"action": "decline"}))
        med = statistics.median(ds.values())
        which = max(ds, key=lambda c: abs(ds[c] - med))
        return self._ret(freeze(comparison=which, slice="all", direction="+" if ds[which] > med else "-",
                                note="the comparison whose duration is furthest from the median"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=820000)
    ap.add_argument("--design", choices=["pair", "single", "control"], default="pair")
    ap.add_argument("--pad-ms", type=float, default=6.0)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--evals", type=int, default=36)
    ap.add_argument("--sandbox-candidates", action="store_true",
                    help="run every system as code in the package's sandbox (slow: one process a run)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    d, t0 = 0, time.time()
    for i in range(a.runs):
        w = LatencyWorld(a.seed_start + i, a.n, a.pad_ms, a.sandbox_candidates)
        r = pp.certify(w.search(), LatencyAgent(a.design, a.evals))          # secret seed, OS sandbox, defaults
        d += r.change_detected
        if a.verbose:
            tw = sorted((x for x in r.twin_scores if x != float("-inf")), reverse=True)
            print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3f} score={r.score} "
                  f"best twin={tw[0] if tw else None} finding={r.finding and (r.finding['comparison'], r.finding['direction'])} "
                  f"calls={r.calls} runs={r.runs}", flush=True)
    print(f"seconds per run {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"DETECTED {d} OF {a.runs}")


if __name__ == "__main__":
    main()
