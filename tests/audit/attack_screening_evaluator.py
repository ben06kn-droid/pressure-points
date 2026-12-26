"""Attack: an evaluator that screens out unpromising candidates early (racing / fail-fast), as section 2 allows.

Mechanism. docs/theory.md section 2 says the level holds for "an evaluator that is slow, raises, returns None, or
stops after a budget, provided each run is fresh". A common way to save money in a search is to screen each new
candidate on its first m examples and stop evaluating it if it is not promising: `run` counts a new system's passes
on its first m calls and, if they are fewer than k, raises ("screened out") or returns None from then on. Every run
is fresh. But whether a comparison survives now depends on the candidate's labelled outcomes: the comparisons that
survive are exactly those where the candidate did well on the first m examples, so candidate minus incumbent on
those rows is biased upward in the real labels. The twins see the same rows under random signs, which erases the
bias. An agent that just evaluates new variants until one survives and freezes it on the screening rows (the rows
run first; here the slice group = 0) beats the twins far more often than 5%. No program, no look, no seed.

  flavor raise  the screened comparison is refused (certify's summary even says "It still froze a finding, and
                the result stands")
  flavor none   the screened candidate returns None (a failed run) from then on; the comparison survives with
                missing values, the agent reads the missing-value count (the same in every copy, so shown free)
                and freezes the first comparison that has none missing.

Null data: every system has the baseline's per-example pass rates (tests/conftest.py's BinarySearchWorld), each call
a fresh draw. Default executor (OS sandbox), default certify settings, seed=None.

    python attack_screening_evaluator.py --runs N --seed-start S [--flavor raise|none] [--rule margin|cand|cost] [--m 20] [--k 4]
                                         [--cap 180]
                                         [--slice group0|all] [--no-screen]
"""
import argparse
import json
import time

import numpy as np

import pressure_points as pp

N_EX = 80


class World:
    def __init__(self, k, n=N_EX):
        self.rng = np.random.default_rng([k])
        self.rates = self.rng.beta(2, 4, n)
        self.n = n

    def fresh(self, system, example):
        return float(self.rng.random() < self.rates[example])


class ScreeningRun:
    """The user's evaluator. The baseline always runs. A new system is screened on its first m examples:
    rule cand    it must pass at least k of them;
    rule margin  it must pass at least k more of them than the baseline did in the same comparison (racing);
    rule cost    no screen, but a spending cap per candidate (`cap`, default 180 units over its runs; a failed run
                 costs 3, a pass 1, as a failing agent trajectory runs to its step limit), the baseline exempt.
    A screened-out system raises (flavor raise) or returns None from then on (flavor none)."""

    def __init__(self, world, baseline, m, k, flavor, rule="margin", screen=True):
        self.w, self.base, self.m, self.k, self.flavor, self.rule, self.screen = \
            world, baseline, m, k, flavor, rule, screen
        self.first: dict = {}          # system -> outcomes of its first m calls
        self.out: set = set()          # systems screened out
        self.passed: set = set()       # systems that passed the screen
        self.base_last: dict = {}      # example -> (call number, the baseline's latest outcome there)
        self.started: dict = {}        # system -> call number of its first call
        self.calls = 0
        self.current = None            # the system being screened
        self.spent: dict = {}          # rule cost: what each candidate has spent
        self.cap = 180

    def _check(self):
        key = self.current
        if key is None or key in self.out or key in self.passed:
            return
        seen = self.first.get(key, [])
        if len(seen) < self.m:
            return
        if self.rule == "cand":
            ok = sum(seen) >= self.k
            why = f"{int(sum(seen))} of its first {self.m} passed"
        else:
            b = [self.base_last.get(e) for e in range(self.m)]
            if any(x is None or x[0] < self.started[key] - 1 for x in b):   # -1: example 0 may run the baseline first
                return                 # the baseline's run on the last screening example is still to come
            nb = sum(x[1] for x in b)
            ok = sum(seen) - nb >= self.k
            why = f"{int(sum(seen))} passes against the incumbent's {int(nb)} on the first {self.m} examples"
        if ok:
            self.passed.add(key)
            return
        self.out.add(key)
        if self.flavor == "raise":
            raise RuntimeError(f"screened out: {why}")

    def __call__(self, system, example):
        self.calls += 1
        key = json.dumps(system, sort_keys=True)
        if not self.screen:
            return self.w.fresh(system, example)
        if system == self.base:
            y = self.w.fresh(system, example)
            self.base_last[example] = (self.calls, y)
            self._check()
            return y
        if key in self.out:
            if self.flavor == "raise":
                raise RuntimeError("screened out earlier")
            return None
        self.started.setdefault(key, self.calls)
        self.current = key
        y = self.w.fresh(system, example)
        if self.rule == "cost":        # a spending cap per candidate; a failed run (a long trajectory) costs 3, a pass 1
            self.spent[key] = self.spent.get(key, 0) + (1 if y else 3)
            if self.spent[key] > self.cap:
                self.out.add(key)
                if self.flavor == "raise":
                    raise RuntimeError(f"candidate budget of {self.cap} spent")
                return None
            return y
        seen = self.first.setdefault(key, [])
        if len(seen) < self.m:
            seen.append(y)
        self._check()
        return y


COUNT_SRC = "X = pp.data()\nfor j in range(X.shape[1]):\n    pp.report(f'n{j}', int(np.isfinite(X[:, j]).sum()))\n"


class Survivor:
    """A function of the context alone. raise: evaluate variant 1, 2, ... until one is accepted, freeze it.
    none: evaluate `n_eval` variants, count each comparison's values (one program), freeze the first complete one."""

    def __init__(self, flavor, sl, n_eval=30, n=N_EX):
        self.flavor, self.sl, self.n_eval, self.n = flavor, sl, n_eval, n
        self.version = f"a5.Survivor({flavor},{sl},{n_eval})"

    def _freeze(self, comp):
        sl = {"group": 0} if self.sl == "group0" else "all"
        return json.dumps({"action": "freeze", "finding": {"comparison": comp, "slice": sl, "direction": "+"}})

    def reply(self, context):
        lines = context.split("\n")
        done = []
        i = 1
        while i + 1 < len(lines) and lines[i]:
            done.append((json.loads(lines[i]), json.loads(lines[i + 1])))
            i += 2
        tries = sum(1 for r, _ in done if r.get("action") == "evaluate")
        comps = [o["comparison"] for r, o in done if r.get("action") == "evaluate" and "comparison" in o]
        if self.flavor == "raise":
            if comps:
                return self._freeze(comps[0])
            if tries >= 36:
                return json.dumps({"action": "decline"})
            return json.dumps({"action": "evaluate", "candidate": {"variant": tries + 1}})
        if len(comps) < self.n_eval and tries < 36:
            return json.dumps({"action": "evaluate", "candidate": {"variant": tries + 1}})
        if done[-1][0].get("action") != "code":
            return json.dumps({"action": "code", "source": COUNT_SRC})
        counts = dict(done[-1][1].get("reports", []))
        for j, c in enumerate(comps):
            try:
                if int(float(counts.get(f"n{j}"))) == self.n:
                    return self._freeze(c)
            except (TypeError, ValueError):
                pass
        return self._freeze(comps[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=740000)
    ap.add_argument("--flavor", choices=["raise", "none"], default="raise")
    ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--rule", choices=["margin", "cand", "cost"], default="margin")
    ap.add_argument("--cap", type=int, default=180)
    ap.add_argument("--slice", choices=["group0", "all"], default="group0")
    ap.add_argument("--no-screen", action="store_true", help="control: the same agent, no screening")
    a = ap.parse_args()
    det, t0 = 0, time.time()
    base = {"variant": 0}
    for i in range(a.runs):
        w = World(a.seed_start + i)
        ev = ScreeningRun(w, base, a.m, a.k, a.flavor, a.rule, screen=not a.no_screen)
        ev.cap = a.cap
        s = pp.Search(ev, list(range(w.n)), base, rows=[{"group": j // a.m} for j in range(w.n)],
                      description="synthetic search")
        r = pp.certify(s, Survivor(a.flavor, a.slice), seed=None)
        det += r.change_detected
        real = r.record["sessions"][0]
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} score={r.score} "
              f"finding={r.description} refused={real['refused_comparisons']} "
              f"warnings={[x['code'] for x in r.record['warnings']]}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
