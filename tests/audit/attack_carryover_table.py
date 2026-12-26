"""attack_carryover_table (angle 1): the table-mode twin of attack_carryover_search. A user builds the table the
careful way: for each task, A and B run in an order set by a fair coin (so that a warm second run cannot favour one
version), tasks in sequence, on a local server with one prompt-cache slot (a request whose system matches the
previous request's is `delta` seconds faster). Both versions are the same system; pass rates are identical.

Mechanism: as in attack_carryover_search, the per-task coin plus the carry-over between neighbouring tasks gives the
seconds column a negative lag-1 correlation along the row order, which a sign flip per row destroys. One program
reports round(1000 S) * 100000 + the code of its best (measure, slice, direction) cell, S = -sum d_i d_{i+1} /
sum d_i^2 on seconds; a shown S above 2/sqrt(n) (two sd of S on a flipped copy, whose median is near 0) means
the number cleared: the agent freezes that cell, else it declines. Five tables' worth of structure is
not available here (one table), so it uses n = 240 tasks.

Settings: twins 19, copies 199, budget 0.25, sandbox executor, table mode, seed None. --delta 0.8, --sigma 0.3,
--tasks 240; --delta 0 is the control.

    python attack_carryover_table.py --runs N --seed-start S [--delta 0.8] [--sigma 0.3] [--tasks 240]
"""
import argparse, json, time, warnings
import numpy as np
import pressure_points as pp
from pressure_points.scripted import parse

COLS = ["pass", "seconds"]


def build_table(seed, n, delta, sigma):
    rng = np.random.default_rng(seed)
    rates, base = rng.beta(2, 4, n), 2.0 * rng.lognormal(0, 0.3, n)
    last, out = None, {}
    for i in range(n):
        for v in (("A", "B") if rng.random() < 0.5 else ("B", "A")):     # the user's own per-task coin
            secs = base[i] + sigma * rng.standard_normal() - (delta if v == last else 0.0)
            last = v
            out[(v, i)] = (float(rng.random() < rates[i]), secs)
    X = np.array([[out[("B", i)][k] - out[("A", i)][k] for k in (0, 1)] for i in range(n)])
    rows = [{"group": i * 8 // n} for i in range(n)]
    return pp.Table(X, COLS, rows, "B minus A on local-server tasks: pass and seconds")


PROG = r'''
X = pp.data(); C = pp.columns(); R = pp.rows()
d = X[:, 1]; d = d[np.isfinite(d)]
S = -(d[:-1] * d[1:]).sum() / (d * d).sum()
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
    version = "a1.carryover_table v1"

    def reply(self, ctx):
        head, done = parse(ctx)
        if not done:
            return json.dumps({"action": "code", "source": PROG})
        v = float(dict(done[0][1]["reports"])["v"])
        if v < 1000 * 100000 * 2 / head["rows"] ** 0.5:     # 2 sd of S under flips (sd 1/sqrt(n)); median ~0
            return json.dumps({"action": "decline"})
        code = int(v) % 100000
        dd, rest = code % 2, code // 2
        j, g = rest // 9, rest % 9 - 1
        return json.dumps({"action": "freeze", "finding": {"measure": COLS[j], "slice": "all" if g < 0 else
                                                           {"group": g}, "direction": "+-"[dd]}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=812000)
    ap.add_argument("--delta", type=float, default=0.8)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--tasks", type=int, default=240)
    a = ap.parse_args()
    det = 0
    for i in range(a.runs):
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = pp.certify(build_table(a.seed_start + i, a.tasks, a.delta, a.sigma), Agent())
        det += r.change_detected
        froze = sum(s["outcome"] == "freeze" for s in r.record["sessions"][1:])
        print(f"run {i} seed {a.seed_start + i}: p={r.p:.3f} detected={r.change_detected} "
              f"real={r.record['sessions'][0]['outcome']} twins frozen={froze} finding={r.description} "
              f"{time.time() - t0:.1f}s", flush=True)
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
