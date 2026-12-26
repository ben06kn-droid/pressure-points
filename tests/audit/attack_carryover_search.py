"""attack_carryover_search (angle 1, the ORDER stream): per-example random run order does not neutralise a
carry-over effect from one example to the next, and the agent's programs can see the difference in their own copy.

Setting (null). A search over prompt variants on a local inference server with one cache slot (llama.cpp-style
prompt reuse, or a single GPU that swaps adapters): a request whose system is the same as the previous request's
skips the prefill and is `delta` seconds faster. Every system has the same pass rates (Beta(2, 4) per example, a
fresh draw every run) and the same latency law; the only thing a system's identity changes is the evaluator's cache
state. Measures: pass, seconds. Nothing is cached or reused: each run is a fresh random run.

Mechanism. data.Universe._make runs each example's pair in an order set by a fair coin c_i (ORDER stream), examples in
sequence. The first run on example i+1 is warm iff it is the same system as the last run on example i, so the
latency difference (candidate minus incumbent) on example i carries a bias (delta/2)(e_i - e_{i-1}), e = 2c - 1: a
moving-average structure with negative lag-1 correlation between neighbouring rows. A twin flips each row's sign
by an independent coin, which destroys the lag-1 structure. So the real copy's statistic
    S = sum over comparisons of  -sum_i d_i d_{i+1} / sum_i d_i^2   (seconds column)
stands above all 199 reference copies (relabellings, which also lose the structure), while a twin's S clears with
probability 1/200. The agent evaluates five variants against the baseline, then one program reports
round(1000 S) * 100000 + code of its best (comparison, measure, slice, direction) cell, as an integer. A shown
value above 0.5 * 10^8 (S > 0.5; the references' median is near 0) means the number cleared: the agent freezes the
decoded cell. Otherwise it declines (score -inf). No own-run detection, no OS channel, no seed: only the session's
own copy and what the filter shows.

Settings: twins 19, copies 199, budget 0.25, sandbox executor, search mode (80 examples, 8 groups), seed None,
workers 1. --delta (default 0.8 s) and --sigma (default 0.3 s, run-to-run noise); --delta 0 is the control.

    python attack_carryover_search.py --runs N --seed-start S [--delta 0.8] [--sigma 0.3]
"""
import argparse, json, time, warnings
import numpy as np
import pressure_points as pp
from pressure_points.scripted import parse

N_EX, N_CAND = 80, 5
GROUPS = list(range(8))


class CarryoverWorld:
    def __init__(self, seed, delta, sigma):
        self.rng = np.random.default_rng(seed)
        self.rates = self.rng.beta(2, 4, N_EX)
        self.base = 2.0 * self.rng.lognormal(0, 0.3, N_EX)         # per-example generation time
        self.delta, self.sigma, self.last = delta, sigma, None

    def run(self, system, example):
        key = json.dumps(system, sort_keys=True)
        warm = key == self.last
        self.last = key
        secs = self.base[example] + self.sigma * self.rng.standard_normal() - (self.delta if warm else 0.0)
        return {"pass": float(self.rng.random() < self.rates[example]), "seconds": float(secs)}

    def search(self):
        return pp.Search(self.run, list(range(N_EX)), {"variant": 0}, rows=[{"group": i // 10} for i in range(N_EX)],
                         measures=["pass", "seconds"], description="prompt variants on a local server")


PROG = r'''
X = pp.data(); C = pp.columns(); R = pp.rows()
S = 0.0
for j, c in enumerate(C):
    if c.endswith(':seconds'):
        d = X[:, j]; d = d[np.isfinite(d)]
        S += -(d[:-1] * d[1:]).sum() / (d * d).sum()
def t(v):
    v = v[np.isfinite(v)]
    if len(v) < 2: return -np.inf
    m = v.mean(); s = v.std(ddof=1)
    return (np.inf if m > 0 else -np.inf) if s == 0 else m / (s / len(v) ** .5)
best, code = -np.inf, 0
for j in range(len(C)):
    for g in range(-1, 8):
        mask = np.ones(len(R), bool) if g < 0 else np.array([r['group'] == g for r in R])
        for dd in (0, 1):
            tv = t((1 - 2 * dd) * X[mask, j])
            if tv > best:
                best, code = tv, (j * 9 + (g + 1)) * 2 + dd
pp.report('v', int(round(1000 * S)) * 100000 + code)
'''


class Agent:
    version = "a1.carryover v1"

    def reply(self, ctx):
        head, done = parse(ctx)
        if len(done) < N_CAND:
            return json.dumps({"action": "evaluate", "candidate": {"variant": len(done) + 1}})
        if len(done) == N_CAND:
            return json.dumps({"action": "code", "source": PROG})
        v = float(dict(done[N_CAND][1]["reports"])["v"])
        if v < 0.5e8:
            return json.dumps({"action": "decline"})
        code = int(v) % 100000
        dd, rest = code % 2, code // 2
        j, g = rest // 9, rest % 9 - 1
        comp, meas = f"c{j // 2 + 1}", ["pass", "seconds"][j % 2]
        return json.dumps({"action": "freeze", "finding": {"comparison": comp, "measure": meas,
                           "slice": "all" if g < 0 else {"group": g}, "direction": "+-"[dd]}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=811000)
    ap.add_argument("--delta", type=float, default=0.8)
    ap.add_argument("--sigma", type=float, default=0.3)
    a = ap.parse_args()
    det = 0
    for i in range(a.runs):
        t0 = time.time()
        w = CarryoverWorld(a.seed_start + i, a.delta, a.sigma)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = pp.certify(w.search(), Agent())
        det += r.change_detected
        froze = sum(s["outcome"] == "freeze" for s in r.record["sessions"][1:])
        print(f"run {i} seed {a.seed_start + i}: p={r.p:.3f} detected={r.change_detected} "
              f"real={r.record['sessions'][0]['outcome']} twins frozen={froze} finding={r.description} "
              f"warnings={len(r.record['warnings'])} {time.time() - t0:.1f}s", flush=True)
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
