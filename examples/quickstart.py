"""Quickstart: synthetic comparisons, a scripted analyst, no model calls (about 30 seconds).

The certify calls pass explicit seeds so the printed counts repeat; the scripted analyst cannot see them. With a
model agent, leave the seed out (a fresh secret one each call).

A hundred comparisons where nothing changed, and ten where version B is better at one kind of task. The test's
promise is about the first kind: a change is reported in at most 5% of them on average, whatever the analyst does
(so about 5 of 100, give or take a few). The scripted analyst is code you can read, so the hundred null comparisons
run in this process; the ten others run its programs in the operating system's sandbox, as an agent's would.

    python examples/quickstart.py
    python examples/quickstart.py --in-process # where no sandbox is available
"""
import argparse

import numpy as np

import pressure_points as pp
from pressure_points.scripted import Greedy

n = 120
rows = [{"suite": ["math", "code", "writing"][i % 3], "difficulty": ["easy", "hard"][i % 2]} for i in range(n)]
columns = ["accuracy", "latency", "tokens", "tool_calls"]
code_rows = [i for i, r in enumerate(rows) if r["suite"] == "code"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--in-process", action="store_true", help="run the ten changed comparisons' programs without the sandbox")
sandbox = not ap.parse_args().in_process


def comparison(seed, changed):
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((n, 4))              # version B minus version A, one row per task
    if changed:
        values[code_rows, 0] += 0.9                   # B's accuracy is higher on code tasks
    what = "B is better at code" if changed else "nothing changed"
    return pp.Table(values, columns, rows, description=f"a synthetic comparison ({what})")


for changed, count in ((False, 100), (True, 10)):
    results = [pp.certify(comparison(seed, changed), Greedy(), unsafe_in_process=not (sandbox and changed), seed=seed)
               for seed in range(count)]
    print(f"{'B better at code' if changed else 'nothing changed'}: a change detected in "
          f"{sum(r.change_detected for r in results)} of {count} comparisons")
    # show one where the test got it right: not flagged when nothing changed, flagged when something did
    shown = next((r for r in results if r.change_detected == changed), results[0])
    print("  for example:\n    " + shown.summary().replace("\n", "\n    ") + "\n")
