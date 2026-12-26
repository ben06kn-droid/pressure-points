# compare, plan and fixed_list

[Back to the README](../README.md)

Three functions for questions fixed before anyone looked. No agent and no twins. All three are built on the same
paired sign-flip test. Swapping which version is A and which is B on a task flips the sign of that task's
difference; when nothing changed that does not change the law of the data. So the observed paired t is ranked among
sign-flipped copies of itself.

`compare` and `fixed_list` default to `seed=0`, a public seed that fixes their random sign flips so the same data
give the same p. No agent is involved, so a public seed costs nothing here. That is unlike `certify`, whose seed
must stay secret.

## `pp.compare(a, b, *, two_sided=True, copies=9999, seed=0)`

Is B different from A?

- **`a`, `b`:** one entry per task, in the same task order. Each entry is a score, or a list of scores from several
  runs (a version's runs are averaged within the task first). A tasks x runs array (or a pandas DataFrame, one row
  per task) works too; a dict is refused, since its keys are not scores. Each run may serve one task only: a run
  shared by two entries (one A run against several B runs, each as its own task, or a task listed twice) breaks the
  test. NaN, None or an empty
  list marks a task as missing; a task missing in either version is dropped. A NaN inside a list of runs is skipped,
  and the task is averaged over its other runs.
- **The test:** the paired t of the per-task differences (B minus A), two-sided by default (`two_sided=False` asks
  whether B is higher). With 16 tasks or fewer every sign vector is used and p is exact, so with very few tasks p
  cannot be small: with 5 tasks the smallest two-sided p is 0.0625. With more tasks it uses `copies` random sign
  vectors, and p is (1 + copies at least as extreme) / (copies + 1), so p is never below 1/(copies + 1).
- **Returns** a `Comparison` with `difference` (the mean of the per-task differences), `p`, `n_tasks` (tasks with a
  value for both versions), `t` and `exact` (every sign vector used). `print()` gives one line.
- **With pass/fail scores** (0 or 1 per run, one run each) the test is a sign test on the tasks where the versions
  disagree (McNemar's test): exact with 16 tasks or fewer, and within random-flip error of it above.
- **Errors:** a and b of different lengths, fewer than 2 usable tasks, entries that cannot be read as numbers (a
  string, for example), infinite values (an infinite score has no paired t), or `copies` below 1.
- **p is never 0.** A statistic that cannot be computed (NaN) counts against B: as the observed statistic it gives
  p = 1, and in a copy it counts as at least as extreme. Very large finite scores are fine (t does not depend on the
  scale, and the package rescales any that would overflow before averaging or squaring), as long as B − A stays within float64's range
  (about 1.8e308): compare refuses a difference beyond it.
- **Give each version the same number of runs on each task.** compare averages each task's runs, and the average of
  10 runs against a single run is not symmetric when the versions are swapped (a single pass/fail run is more
  extreme): with 1 run against 10 on a hard eval, a reviewer measured 26% false positives on 12 tasks. compare warns
  when one version has more runs on every task where the numbers differ (on at least 10 tasks). Numbers that differ
  only because some runs failed at random (NaN) are fine.

**Checking one finding.** Run both versions again, on fresh runs, on the tasks the finding names (for a slice, the
tasks in that slice), and pass those scores to `compare`. Use fresh runs: the runs the agent searched were used to
choose the finding, so they cannot also test it.

## `pp.plan(n_tasks, *, sd=None, disagreement=None, target=None, alpha=0.05, power=0.5, two_sided=True)`

Is the eval big enough?

- **Give one of:**
  - `sd`: the standard deviation across tasks of one task's difference, B minus A, with one run of each version.
    Estimate it from an earlier comparison, or from two runs of the same version.
  - `disagreement`: for pass/fail scores, the share of tasks on which the two versions' results differ.
- **Returns** a `Plan` with `smallest_gain`: the gain in mean score that `compare` detects half the time at
  `alpha` (or `power` of the time). It is inf, with the reason in `why` and in the printed line, when no gain can be
  detected that often: with so few tasks that no p can reach `alpha` (5 or fewer, two-sided at 0.05), or, for
  pass/fail, when too few tasks disagree.
- **With `target`,** also `tasks_needed` (tasks for that gain, at the same spread) and `reruns_needed` (runs of each
  version per task on these tasks; inf when these tasks cannot reach `alpha`). `reruns_needed` is a lower bound:
  reruns divide the spread only as far as it is run-to-run noise. For pass/fail the target must be below the
  disagreement rate, and `reruns_needed` is rougher still (averaged reruns are no longer pass/fail).
- **Its assumptions:** independent tasks, and differences close enough to normal. Up to 12 tasks it simulates the
  exact test; from 13 to 16 tasks it uses the t distribution, a little optimistic there; for pass/fail it uses the
  exact sign test. The full list is in `help(pp.plan)`. Checked against simulation: continuous at 6, 8 and 50
  tasks, pass/fail at 100 ([results.md](results.md)).

## `pp.fixed_list(diffs, *, copies=9999, seed=0)`

Several cells (measures, slices, variants) fixed in advance.

- **`diffs`:** a dict `{cell name: per-task differences (B minus A)}`, every cell over the same tasks in the same
  order, NaN where a task is not in the cell. Or a tasks x cells array (the cells are then named c1, c2, ...).
  Each cell is one difference per task: average a version's runs within a task first (a cell given as a tasks x
  runs array is refused). Every cell needs at least 2 tasks with a value; leave smaller cells out (the LiveClawBench
  example drops cells with under 10 tasks). Infinite values are refused; a cell whose t cannot be computed gets
  `p_adjusted` = 1, and a copy whose largest |t| cannot be computed counts as reaching every cell.
- **Always `copies` random sign flips,** even with few tasks (unlike `compare`), so with one cell and 16 tasks or
  fewer its p can differ slightly from `compare`'s exact p.
- **Returns** a dict `{cell: {"difference", "n_tasks", "t", "p", "p_adjusted"}}`. `p` is the plain two-sided p from
  the t distribution, for reference only. `p_adjusted` is the maxT p (Westfall and Young, 1993): the share of
  sign-flipped copies whose largest |t| over all cells reaches the cell's |t|.
- **A cell with `p_adjusted` ≤ 0.05 is certified,** and the chance that any certified cell is a false one is at most
  5%. That holds only if the list was fixed before anyone looked at the results it covers.
