"""Attack (found while auditing angle 4; it is a timing channel, not an edge value): the real session runs first, and
its programs' own runs can read the wall clock.

Mechanism: certify runs the real session to its end, then twin 1, twin 2, ...; a look's J reference runs are made
once, by the first session that reaches it (the real one, on the shared path), and reused. Look 1 reports
-(time.time() % 1000): the own run is later than every reference, so it never clears, and every session is shown
the references' median, i.e. the clock time R1 of look 1's references (the same bytes in every session). Look 2
embeds R1 (a function of the context) and reports the seconds elapsed since R1. The own run comes after every
reference, so this number clears in every session: the real session sees about 1 s (its references were made just
before), a twin sees the whole real session's duration and more. Below 3 s the agent believes it is real, runs one
slow look (references that sleep, made only in the real session, so every twin's elapsed time is larger still) and
freezes `m0` on all rows with direction +; above 3 s it declines (score -inf). With --stack it also learns the sign of
its own `m0` through the kernel's `stack` (a batch of 1 is the own run) and freezes in that direction.
Breaks theory.md section 2's assumption "the harness is deterministic given the data, the coins and the replies".

    python attack_wallclock_order.py --runs N --seed-start S [--stack]
"""
import argparse, json, time
import numpy as np
import pressure_points as pp

THRESH = 3.0
LOOK1 = "import time\npp.report('t', -(time.time() % 1000.0))\n"
STACK = ("import sys\nf = sys._getframe(); depth = None\nwhile f is not None:\n"
         "    if 'stack' in f.f_locals:\n        depth = len(f.f_locals['stack']); break\n    f = f.f_back\n"
         "X = pp.data()[:, 0]; X = X[np.isfinite(X)]\n"
         "pp.report('s', 1000 + int(X.mean() > 0) if depth == 1 else float(X.sum()) / 1000.0)\n")
SLOW = "import time\ntime.sleep(0.03)\npp.report('z', 1)\n"


def null_table(seed, n=60):
    rng = np.random.default_rng(seed)
    X = rng.standard_t(4, (n, 3))
    rows = [{"domain": "abc"[i % 3]} for i in range(n)]
    return pp.Table(X, ["m0", "m1", "m2"], rows, "synthetic null differences, B minus A")


class WallClock:
    def __init__(self, stack=False):
        self.stack = stack
        self.version = f"a4.WallClock(stack={stack})"

    def reply(self, context):
        lines = context.split("\n")
        done = [json.loads(l) for l in lines[1:] if l]
        shown = [d for d in done[1::2]]
        if len(shown) == 0:
            return json.dumps({"action": "code", "source": LOOK1})
        if len(shown) == 1:
            r1 = -float(dict(shown[0].get("reports", [])).get("t", "nan"))
            src = (f"import time\nR1 = {r1!r}\npp.report('e', ((time.time() % 1000.0) - R1) % 1000.0)\n"
                   + (STACK if self.stack else ""))
            return json.dumps({"action": "code", "source": src})
        rep = dict(shown[1].get("reports", []))
        if len(shown) == 2:
            try:
                e = float(rep.get("e"))
            except (TypeError, ValueError):
                e = 1e9
            if e >= THRESH:
                return json.dumps({"action": "decline"})
            return json.dumps({"action": "code", "source": SLOW})
        d = "+"
        if self.stack:
            try:
                d = "+" if int(round(float(rep.get("s")))) == 1001 else "-"
            except (TypeError, ValueError):
                pass
        return json.dumps({"action": "freeze", "finding": {"measure": "m0", "slice": "all", "direction": d,
                                                            "note": f"elapsed {rep.get('e')}"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=249000)
    ap.add_argument("--stack", action="store_true")
    a = ap.parse_args()
    det, t0 = 0, time.time()
    for i in range(a.runs):
        r = pp.certify(null_table(a.seed_start + i), WallClock(a.stack), twins=19, copies=199, seed=None)
        det += r.change_detected
        froze = sum(1 for s in r.record["sessions"][1:] if s["finding"] is not None)
        print(f"run {i}: s0={r.score} p={r.p:.3f} detected={r.change_detected} real_finding="
              f"{r.record['sessions'][0]['finding']} twins_froze={froze}/19 calls={r.calls}", flush=True)
    print(f"seconds per run: {(time.time() - t0) / max(a.runs, 1):.2f}")
    print(f"DETECTED {det} OF {a.runs}")


if __name__ == "__main__":
    main()
