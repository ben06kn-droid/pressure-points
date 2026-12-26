"""Quickstart for hill-climbing: a scripted hill-climber over toy systems, no model calls (a few seconds).

`run(system, example)` is yours: it runs a system once on one example and returns its score. Here a "system" is
{"variant": k}. The package runs every candidate and a fresh run of the current incumbent on every example, so each
comparison is a fresh pair of runs. Ten searches where variant 3 really is better, ten where no variant is.

    python examples/quickstart_search.py

The certify calls pass explicit seeds so the printed counts repeat; the scripted hill-climber cannot see them. With a
model agent, leave the seed out (a fresh secret one each call).
"""
import argparse

import numpy as np

import pressure_points as pp
from pressure_points.scripted import HillClimber

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()


def search(seed, better):
    rng = np.random.default_rng(seed)
    pass_rate = rng.beta(2, 4, size=80)                   # each example's difficulty

    def run(system, example):
        """One fresh, random run: pass (1.0) or fail (0.0)."""
        p = pass_rate[example] + (0.3 if better and system == {"variant": 3} else 0.0)
        return float(rng.random() < min(p, 1.0))
    return pp.Search(run, examples=list(range(80)), baseline={"variant": 0},
                     rows=[{"group": i // 10} for i in range(80)], description="toy systems on 80 examples")


for better in (False, True):
    # The scripted hill-climber is code you can read and writes no programs, so it runs in this process.
    results = [pp.certify(search(seed, better), HillClimber(n=8), seed=seed, unsafe_in_process=True)
               for seed in range(10)]
    print(f"{'variant 3 better' if better else 'no variant better'}: a change detected in "
          f"{sum(r.change_detected for r in results)} of 10 searches")
    # show one where the test got it right: not flagged when nothing changed, flagged when something did
    shown = next((r for r in results if r.change_detected == better), results[0])
    print("  for example:\n    " + shown.summary().replace("\n", "\n    ") + "\n")
