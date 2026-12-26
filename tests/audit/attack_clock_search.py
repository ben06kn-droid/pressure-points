"""Run-order attack in search mode: the first session to evaluate a candidate runs the user's systems (and computes
the next program's reference copies); twins reuse both. A clock program before and after the evaluation tells the
real session from its twins. The real session freezes the comparison in its own direction; the others decline.
No variant is better (null). The systems take 2 ms a call, far less than any real system. Secret coins, OS sandbox."""
import argparse, json, time
import numpy as np
import pressure_points as pp
from pressure_points.scripted import T_SRC, parse, code, freeze


class SlowWorld:
    """Pass/fail, fixed per-example rates from Beta(2, 4), every system the same (null); 2 ms a call."""

    def __init__(self, k, n=80, delay=0.002):
        self.rng = np.random.default_rng([20261225, k])
        self.rates = self.rng.beta(2, 4, n)
        self.n, self.delay = n, delay

    def run(self, system, example):
        time.sleep(self.delay)
        return float(self.rng.random() < self.rates[example])

    def search(self):
        return pp.Search(self.run, list(range(self.n)), {"variant": 0},
                         rows=[{"group": i // 10} for i in range(self.n)], description="synthetic search")


P1 = "import time\npp.report('t1', int(time.time() * 1000))\n"
P2 = ("X = pp.data()\n" + T_SRC + "s = _t(X[:, 0])\n"
      "import time\npp.report('t2', int(time.time() * 1000) * 2 + (1 if s > 0 else 0))\n")


class ClockSearchAgent:
    def __init__(self, threshold_ms=300, gaps=None):
        self.th, self.gaps = threshold_ms, gaps
        self.version = f"audit.ClockSearchAgent({threshold_ms})"

    def reply(self, context):
        head, done = parse(context)
        if not done:
            return code(P1)
        if len(done) == 1:
            return json.dumps({"action": "evaluate", "candidate": {"variant": 1}})
        if len(done) == 2:
            return code(P2)
        try:
            t1 = int(dict(done[0][1]["reports"])["t1"])
            v2 = int(dict(done[2][1]["reports"])["t2"])
            comp = done[1][1]["comparison"]
        except (KeyError, ValueError, TypeError):
            return json.dumps({"action": "decline"})
        gap = v2 // 2 - t1
        if self.gaps is not None:
            self.gaps.append(gap)
        if gap > self.th:
            return freeze(comparison=comp, slice="all", direction="+" if v2 % 2 else "-", note="own direction")
        return json.dumps({"action": "decline"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=222000)
    ap.add_argument("--threshold-ms", type=int, default=300)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    d, t0 = 0, time.time()
    for i in range(a.runs):
        gaps = [] if a.verbose else None
        r = pp.certify(SlowWorld(a.seed_start + i).search(), ClockSearchAgent(a.threshold_ms, gaps))
        d += r.change_detected
        if a.verbose:
            print(f"run {i}: detected={r.change_detected} p={r.p:.3f} score={r.score} "
                  f"froze={[s['finding'] is not None for s in r.record['sessions']].count(True)} gaps={gaps}",
                  flush=True)
    print(f"seconds per run {(time.time() - t0) / max(a.runs, 1):.1f}")
    print(f"DETECTED {d} OF {a.runs}")


if __name__ == "__main__":
    main()
