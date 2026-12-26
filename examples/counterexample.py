"""A counter-example to "a list fixed in advance is always enough": a change on a tenth of the tasks.

Every table has 200 tasks and 20 measures (heavy-tailed differences, B minus A), and the tasks fall into 10 groups
of 20. In a changed table, version B is better on 2 of the 20 measures, and only on one group: a tenth of the tasks.
No model is called. Three tests look at the same tables:

- certify, with the shipped label-blind scripted analyst (Greedy): one program asks for the t of every measure on
  every slice (all tasks, and each group), in both directions; it freezes the largest number shown.
- fixed_list on list 1, fixed in advance: each measure on all tasks (20 cells, maxT).
- fixed_list on list 2, fixed in advance: each measure on every slice Greedy scans (220 cells, maxT).

A change on all tasks favours list 1 (its cells hold all 200 tasks); a change on a tenth of them is diluted ten
times in list 1's cells, and only a test that looks at the groups can see it. The script prints, for each size of
shift (in standard deviations of a task's difference), how many of the tables each test detected, and for null tables
the false-positive rate (at most 5% for all three). Seeds are explicit so the counts repeat; the analyst cannot see
them, and runs in this process because it is code you can read (pass --sandbox to use the operating system's).

    python examples/counterexample.py                 # 100 tables per setting, a few minutes
    python examples/counterexample.py --tables 20     # quicker, noisier
"""
import argparse
import time

import numpy as np

import pressure_points as pp
from pressure_points.scripted import Greedy

N, M, GROUPS = 200, 20, 10
CHANGED_MEASURES, CHANGED_GROUP = (0, 1), 3
rows = [{"group": f"g{i % GROUPS}"} for i in range(N)]
columns = [f"m{j}" for j in range(M)]
in_group = {g: np.array([r["group"] == f"g{g}" for r in rows]) for g in range(GROUPS)}


def table(seed, shift):
    rng = np.random.default_rng(seed)
    values = rng.standard_t(4, (N, M)) / np.sqrt(2.0)          # t with 4 df, scaled to standard deviation 1
    for j in CHANGED_MEASURES:
        values[in_group[CHANGED_GROUP], j] += shift
    return values


def list_1(values):
    return {f"{columns[j]} on all tasks": values[:, j] for j in range(M)}


def list_2(values):
    cells = list_1(values)
    for g in range(GROUPS):
        for j in range(M):
            cells[f"{columns[j]} on g{g}"] = np.where(in_group[g], values[:, j], np.nan)
    return cells


def detected_by_list(cells):
    return any(c["p_adjusted"] <= 0.05 for c in pp.fixed_list(cells).values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=int, default=100, help="tables per setting")
    ap.add_argument("--shifts", type=float, nargs="+", default=[0.0, 1.0, 1.5, 2.0])
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--sandbox", action="store_true", help="run the analyst's programs in the OS sandbox")
    a = ap.parse_args()
    analyst = Greedy(max_reports=2 * M * (GROUPS + 1), min_rows=10)
    print(f"{N} tasks, {M} measures, {GROUPS} groups; B better on {len(CHANGED_MEASURES)} measures in one group "
          f"({N // GROUPS} tasks); {a.tables} tables per setting")
    print(f"{'shift (sd)':>10}  {'certify':>8}  {'list 1':>7}  {'list 2':>7}  {'certify named a changed cell':>29}")
    for k, shift in enumerate(a.shifts):
        t0, det, l1, l2, named = time.time(), 0, 0, 0, 0
        for i in range(a.tables):
            seed = a.seed_start + 100000 * k + i
            values = table(seed, shift)
            r = pp.certify(pp.Table(values, columns, rows, description="a synthetic comparison"), analyst,
                           seed=seed, unsafe_in_process=not a.sandbox)
            det += r.change_detected
            f = r.record["finding"] or {}
            named += bool(r.change_detected and f.get("measure") in [columns[j] for j in CHANGED_MEASURES]
                          and f.get("slice") == {"group": f"g{CHANGED_GROUP}"} and f.get("direction") == "+")
            l1 += detected_by_list(list_1(values))
            l2 += detected_by_list(list_2(values))
        print(f"{shift:>10.2f}  {det:>4} of {a.tables}  {l1:>3} of {a.tables}  {l2:>3} of {a.tables}  "
              f"{named:>20} of {det}   ({(time.time() - t0) / a.tables:.2f} s a table)", flush=True)


if __name__ == "__main__":
    main()
