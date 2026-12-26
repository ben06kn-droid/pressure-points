"""Attack: an evaluator's budget guard that reports progress in its exception text gives the agent labelled
aggregates, through the refusal line, which is shown unfiltered.

Mechanism. docs/theory.md section 2 allows an evaluator that raises or stops after a budget. A natural budget guard
raises with a progress line: "budget spent after N runs; pass rate so far: baseline 0.31, variant 1 0.36, ...".
certify shows "comparison refused: run raised RuntimeError: <first 300 characters>" to every session that asks for
that key, identically, so nothing in the display filter sees it. But a per-system pass rate is a function of the
real labels (which run was the candidate), not of the sign-free canonical form. The agent evaluates 8 variants, burns
comparisons until the budget refuses one, reads the per-variant rates, and freezes the comparison of the variant
the message says did best, direction "+". Every session freezes the same comparison; in the real labels it is the
best of 8, in each twin it is under random signs.

  --no-progress   control: the same guard with a bare message ("evaluation budget spent")

Null data: every system has the baseline's per-example pass rates, fresh draws. Default executor (the agent writes
no programs), default certify settings, seed=None.

    python attack_refusal_message.py --runs N --seed-start S [--no-progress]
"""
import argparse
import json
import re
import time

import numpy as np

import pressure_points as pp

N_EX = 80
N_VAR = 8


class World:
    def __init__(self, k, n=N_EX):
        self.rng = np.random.default_rng([k])
        self.rates = self.rng.beta(2, 4, n)
        self.n = n

    def fresh(self, system, example):
        return float(self.rng.random() < self.rates[example])


class Guarded:
    def __init__(self, world, cap, progress=True):
        self.w, self.cap, self.progress = world, cap, progress
        self.calls, self.tot = 0, {}

    def __call__(self, system, example):
        self.calls += 1
        if self.calls > self.cap:
            if not self.progress:
                raise RuntimeError("evaluation budget spent")
            rates = " ".join(f"{name}={p / n:.3f}" for name, (p, n) in sorted(self.tot.items()))
            raise RuntimeError(f"budget spent after {self.cap} runs; pass rates so far: {rates}")
        y = self.w.fresh(system, example)
        name = "base" if system.get("variant") == 0 else f"v{system.get('variant', 'x')}"
        p, n = self.tot.get(name, (0, 0))
        self.tot[name] = (p + y, n + 1)
        return y


class Reader:
    def __init__(self):
        self.version = "a5.Reader"

    def reply(self, context):
        lines = context.split("\n")
        done = []
        i = 1
        while i + 1 < len(lines) and lines[i]:
            done.append((json.loads(lines[i]), json.loads(lines[i + 1])))
            i += 2
        comps = {o["candidate"].get("variant"): o["comparison"] for r, o in done
                 if r.get("action") == "evaluate" and "comparison" in o}
        refusals = [o["error"] for _, o in done if "comparison refused" in str(o.get("error", ""))]
        if len(comps) < N_VAR and not refusals:
            return json.dumps({"action": "evaluate", "candidate": {"variant": len(comps) + 1}})
        if not refusals:
            return json.dumps({"action": "evaluate", "candidate": {"variant": 100 + len(done)}})   # burn
        rates = dict(re.findall(r"v(\d+)=([0-9.]+)", refusals[0]))
        best = max((float(r), int(v)) for v, r in rates.items() if int(v) in comps) if rates else None
        which = comps[best[1]] if best else comps[1]
        return json.dumps({"action": "freeze", "finding": {"comparison": which, "slice": "all", "direction": "+"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=740800)
    ap.add_argument("--no-progress", action="store_true")
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        w = World(a.seed_start + i)
        ev = Guarded(w, cap=(N_VAR + 2) * 2 * w.n + 7, progress=not a.no_progress)
        s = pp.Search(ev, list(range(w.n)), {"variant": 0}, rows=[{"group": j // 10} for j in range(w.n)],
                      description="synthetic search")
        r = pp.certify(s, Reader(), seed=None)
        det += r.change_detected
        print(f"run {i} seed {a.seed_start + i}: detected={r.change_detected} p={r.p:.3g} score={r.score} "
              f"finding={r.description}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
