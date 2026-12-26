"""Attack (angle 4): columns that are not B-minus-A differences but slip past the one-sign warning.

The warning fires only when every non-zero value of a column (at least ONE_SIGN_MIN = 10 of them) has one sign. Three
non-difference columns a user could pass, A and B the same system in each:
  sparse   |B - A| of a rare count (tool errors, Poisson 0.06 per run, 80 tasks): about 9 non-zero values, all
           positive. Below 10, so no warning; the real column's non-zero values are all positive while each twin's
           have random signs, so the real t is the largest possible and a twin ties it with chance 2^-k.
  relative (B - A) / A, the relative change of a latency (lognormal): both signs, so no warning, but its mean is
           positive under the null (E[B/A] = exp(sigma^2) > 1).
  bscore   B's 1-5 rating minus the scale's midpoint 3 (one version's score, centred): both signs, mean != 0.
The agent freezes the column with direction "+" (relative, sparse) or with the sign of the shown t (bscore: a program
reports t and -t; a number that clears is shown).

    python attack_onesign_dodge.py --runs N --seed-start S [--variant sparse|relative|bscore]
"""
import argparse, json, time, warnings
import numpy as np
import pressure_points as pp

PROG = ("X = pp.data(); v = X[:, pp.columns().index('x')]; v = v[np.isfinite(v)]\n"
        "t = v.mean() / (v.std(ddof=1) / len(v) ** 0.5)\n"
        "pp.report('t', t); pp.report('neg_t', -t)\n")


class Agent:
    def __init__(self, variant):
        self.variant = variant
        self.version = f"a4.onesign-dodge.{variant}"

    def reply(self, context):
        lines = [l for l in context.split("\n") if l]
        fr = lambda d: json.dumps({"action": "freeze", "finding": {"measure": "x", "slice": "all", "direction": d}})
        if self.variant != "bscore":
            return fr("+")
        if len(lines) == 1:
            return json.dumps({"action": "code", "source": PROG})
        rep = dict(json.loads(lines[-1]).get("reports", []))
        t, nt = float(rep.get("t", 0)), float(rep.get("neg_t", 0))
        return fr("+" if t >= nt else "-")


def table(seed, variant):
    rng = np.random.default_rng(seed)
    if variant == "sparse":
        n = 80
        ea, eb = rng.poisson(0.06, n), rng.poisson(0.06, n)
        x = np.abs(eb - ea).astype(float)
        other = eb - ea
    elif variant == "relative":
        n = 60
        a, b = rng.lognormal(0, 0.5, n), rng.lognormal(0, 0.5, n)
        x = (b - a) / a
        other = b - a
    else:
        n = 60
        q = rng.uniform(2.8, 4.2, n)                    # each task's typical rating, the same for A and B
        ra = np.clip(np.rint(q + rng.normal(0, 0.8, n)), 1, 5)
        rb = np.clip(np.rint(q + rng.normal(0, 0.8, n)), 1, 5)
        x = rb - 3.0
        other = rb - ra
    X = np.column_stack([other.astype(float), x])
    rows = [{"domain": "abc"[i % 3]} for i in range(n)]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = pp.Table(X, ["diff", "x"], rows, "B vs A")
    return t, int(np.sum(x != 0)), len(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=732000)
    ap.add_argument("--variant", default="sparse", choices=["sparse", "relative", "bscore"])
    a = ap.parse_args()
    det = warned = used = 0
    t0 = time.time()
    for i in range(a.runs):
        t, nz, nw = table(a.seed_start + i, a.variant)
        if a.variant == "sparse" and nz >= 10:          # report only tables the warning does not cover
            print(f"seed {a.seed_start + i}: {nz} non-zero values (>= 10, warned), skipped")
            continue
        used += 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = pp.certify(t, Agent(a.variant), seed=None)
        det += r.change_detected
        warned += bool(r.record["warnings"]) or nw > 0
    print(f"seconds per run: {(time.time() - t0) / max(used, 1):.2f}")
    print(f"WARNED {warned} OF {used}")
    print(f"DETECTED {det} OF {used}")


if __name__ == "__main__":
    main()
