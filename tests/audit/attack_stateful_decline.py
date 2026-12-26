"""Attack: an agent object that remembers its previous calls (forbidden by the docs, not checked by the code).

certify runs the real session first (k = 0), then twins 1..K, through one reply store. The real session's contexts
are all new, so every reply it needs is an agent call; a twin makes a call only where its context differs from one
already answered, i.e. after one of its own numbers cleared. So, inside one certify call, every call made after the
agent's first freeze is for a twin that left the shared path. This agent is the shipped Greedy, except that after it
has frozen once it declines everything: the real session keeps its own clears, the twins that cleared lose theirs.

    python attack_stateful_decline.py --runs N --seed-start S   (secret coins, default sandbox executor)
"""
import argparse
import time

import numpy as np

import pressure_points as pp
from pressure_points.scripted import Greedy

COLUMNS = [f"m{j}" for j in range(6)]


def null_table(k, n=60, p=6, rho=0.3, df=4):
    rng = np.random.default_rng([20261224, k])
    L = np.linalg.cholesky(rho + (1 - rho) * np.eye(p))
    Z = rng.standard_normal((n, p)) @ L.T
    X = Z / np.sqrt(rng.chisquare(df, size=(n, 1)) / df)
    rows = [{"domain": "abc"[i % 3], "difficulty": "EMH"[(i // 3) % 3]} for i in range(n)]
    return pp.Table(X, COLUMNS, rows, "synthetic")


class RememberingGreedy:
    def __init__(self, decline_after_freeze=True):
        self.inner = Greedy(max_reports=36)
        self.frozen = False
        self.on = decline_after_freeze
        self.version = f"audit.RememberingGreedy(on={decline_after_freeze})"

    def reply(self, context):
        if self.on and self.frozen:
            return '{"action": "decline"}'
        r = self.inner.reply(context)
        if '"freeze"' in r:
            self.frozen = True
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=230000)
    ap.add_argument("--control", action="store_true", help="the same agent without the memory (honest Greedy)")
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        k = a.seed_start + i
        r = pp.certify(null_table(k), RememberingGreedy(not a.control), twins=19, copies=199, budget_bits=0.25)
        real = r.record["sessions"][0]
        declined = sum(1 for s in r.record["sessions"][1:] if s["outcome"] == "decline")
        det += r.change_detected
        print(f"seed {k}: p={r.p:.3f} detected={r.change_detected} real_clears={real['clears']} "
              f"twins_declined={declined} calls={r.calls}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
