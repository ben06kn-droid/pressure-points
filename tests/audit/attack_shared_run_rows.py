"""Attack (round 3, angle 4): a Table whose rows share a run. The user has one run of A and R runs of B per task and
makes one row per (task, B run): d = B_r - A, one run of each version per row, rows tagged {"task": t}. Every column
is an exact difference and has both signs, so no rule the Table docs state is broken and no warning appears.

Mechanism: rows of one task share A's run, so the null law is NOT invariant under per-ROW sign flips (theory.md
section 2's first assumption). With pass/fail scores, within a task every non-zero difference has the same sign in
the real data (all +1 if A failed, all -1 if A passed); per-row flips mix the signs. One program reports the share of
tasks (with >= 2 non-zero rows) whose non-zero rows agree in sign: 1.0 in the real data, about 0.3-0.5 in a twin or a
reference copy, so it clears only in the real session. A second number, that share plus 1 if the all-rows t of
"pass" is positive, tells the real session the direction. The real session freezes "pass", all rows, in the
direction with a positive t; every session that did not see the share clear declines (score -inf). p = 1/20.

    python attack_shared_run_rows.py --runs N --seed-start S [--tasks 40] [--reps 3] [--design rows|cols|dup]
                                     [--agent shared|fixed]

--design cols: one row per task, one column per variant (variant_r - A, the shared A again); the program then uses
the link between a row's sign and its number of non-zero entries (an A pass makes many variants\n-1 at once; an A fail makes few +1), which per-row flips break.
--design dup: one row per (task, suite), 15 of 60 tasks in two suites appear twice (the same runs, equal rows): in
the real data every duplicated pair is equal, in a twin about half are exact negatives. (--tasks 60.)
"""
import argparse, json, time, warnings
import numpy as np
import pressure_points as pp


def null_table(seed, tasks, reps, design):
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.1, 0.6, tasks)                       # the same pass rate for A and B on each task: null
    A = (rng.random(tasks) < rate).astype(float)
    B = (rng.random((tasks, reps)) < rate[:, None]).astype(float)
    if design == "rows":
        X = (B - A[:, None]).reshape(-1, 1)
        rows = [{"task": f"t{t}", "sample": r} for t in range(tasks) for r in range(reps)]
        return pp.Table(X, ["pass"], rows, "pass/fail, B minus A: one row per task and B sample (one A run a task)")
    if design == "dup":
        # one row per (task, suite): 15 of the 60 tasks sit in two suites and appear twice, same runs, same values
        score = rng.normal(0, 1, tasks) - rng.normal(0, 1, tasks)
        pas = (rng.random(tasks) < rate).astype(float) - (rng.random(tasks) < rate).astype(float)
        X = np.column_stack([score, pas])
        suites = [["math"] if t % 2 else ["code"] for t in range(tasks)]
        for t in range(0, tasks, 4):
            suites[t] = ["code", "math"]
        idx = [t for t in range(tasks) for _ in suites[t]]
        rows = [{"task": f"t{t}", "suite": s} for t in range(tasks) for s in suites[t]]
        return pp.Table(X[idx], ["score", "pass"], rows, "score and pass, B minus A: one row per task and suite")
    X = B - A[:, None]
    return pp.Table(X, [f"v{r + 1}" for r in range(reps)], [{"task": f"t{t}"} for t in range(tasks)],
                    "pass/fail: each variant minus the baseline, one row per task")


PROG_ROWS = """
X = pp.data()[:, 0]; R = pp.rows()
g = {}
for x, r in zip(X, R):
    if x != 0 and x == x:
        g.setdefault(r['task'], []).append(x)
multi = [v for v in g.values() if len(v) >= 2]
h = float(np.mean([all(y > 0 for y in v) or all(y < 0 for y in v) for v in multi])) if multi else 0.0
m = X.mean(); t = m / (X.std(ddof=1) / np.sqrt(len(X)) + 1e-300)
pp.report('h', h)
pp.report('g', h + (1.0 if t > 0 else 0.0))
"""

PROG_DUP = """
X = pp.data(); R = pp.rows()
by = {}
for x, r in zip(X, R):
    by.setdefault(r['task'], []).append(x)
pairs = [v for v in by.values() if len(v) == 2 and np.any(v[0] != 0)]
h = float(np.mean([np.array_equal(v[0], v[1]) for v in pairs])) if pairs else 0.0
t = X[:, 0].mean()
pp.report('h', h)
pp.report('g', h + (1.0 if t > 0 else 0.0))
"""

PROG_COLS = """
X = pp.data(); k = X.shape[1]
m = (X != 0).sum(axis=1); sg = np.sign(X.sum(axis=1)); w = (2 * m - k - 1) * (m > 0)
q = float(-(sg * w).sum() / np.sqrt((w ** 2).sum() + 1e-300))   # real data: rows with many non-zeros are negative
t = X[:, 0].mean()
pp.report('h', q)
pp.report('g', q + (100.0 if t > 0 else 0.0))
"""


class FixedFreeze:
    """No program at all: freezes the first column, all rows, "+". Shows the variance part alone: rows that share
    A's run are positively correlated within a task, so the real t has a larger spread than any twin's (whose
    per-row flips break the correlation), and the real session tops the 19 twins more than 1 time in 20."""
    version = "a4r3.FixedFreeze"

    def reply(self, context):
        head = json.loads(context.split("\n")[0])
        return json.dumps({"action": "freeze", "finding": {"measure": head["columns"][0], "slice": "all",
                                                            "direction": "+"}})


class SharedRun:
    def __init__(self, design):
        self.design = design
        self.version = f"a4r3.SharedRun({design})"

    def reply(self, context):
        lines = context.split("\n")
        head = json.loads(lines[0])
        done = [json.loads(l) for l in lines[1:] if l]
        if not done:
            return json.dumps({"action": "code", "source": {"rows": PROG_ROWS, "dup": PROG_DUP, "cols": PROG_COLS}[self.design]})
        rep = dict(done[-1].get("reports", []))
        try:
            h, g = float(rep["h"]), float(rep["g"])
        except (KeyError, ValueError):
            return json.dumps({"action": "decline"})
        if self.design in ("rows", "dup"):
            if h < 0.999:
                return json.dumps({"action": "decline"})
            d = "+" if g >= 1.999 else "-"
            return json.dumps({"action": "freeze", "finding": {"measure": head["columns"][0], "slice": "all",
                                                                "direction": d}})
        # cols: h is the session's own q only when it cleared (a median of reference copies is near 0)
        if h < 2.0:
            return json.dumps({"action": "decline"})
        d = "+" if abs(g - h - 100.0) < 0.5 else "-"      # g clears (= q + 100) exactly when v1's t is positive
        return json.dumps({"action": "freeze", "finding": {"measure": head["columns"][0], "slice": "all",
                                                            "direction": d}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=842000)
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--design", default="rows", choices=["rows", "cols", "dup"])
    ap.add_argument("--agent", default="shared", choices=["shared", "fixed"])
    a = ap.parse_args()
    det, warned, t0 = 0, 0, time.time()
    for i in range(a.runs):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            table = null_table(a.seed_start + i, a.tasks, a.reps, a.design)
            res = pp.certify(table, SharedRun(a.design) if a.agent == "shared" else FixedFreeze(), seed=None)
        warned += bool(w) or bool(res.record.get("warnings"))
        det += res.change_detected
        print(f"run {i} seed {a.seed_start + i}: p={res.p:.3f} score={res.score} detected={res.change_detected} "
              f"finding={res.finding}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"WARNED {warned} OF {a.runs}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
