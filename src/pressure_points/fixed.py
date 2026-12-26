"""Tests for a comparison whose questions were fixed before anyone looked: no agent, no twins.

    compare(a, b)          two versions' per-task scores (one or several runs each): the paired sign-flip test
    fixed_list(diffs)      several cells fixed in advance: each cell's t, and maxT (Westfall and Young) adjusted p
    scan(D, S, signs)      the shared core: t of every measure on every slice under every sign vector

Swapping which version is A and which is B on a task flips the sign of that task's difference; under the null (the
two versions are the same system) that does not change the law of the data. So the observed statistic is ranked
among sign-flipped copies of itself: all 2^n of them when n is small (exact), else `copies` random ones, counted as
(1 + #copies at least as extreme) / (copies + 1), which is also exact for the random-flip test (Hemerik and Goeman,
2018) when the flips are drawn at random. With the default public seed=0 the flips are one fixed draw, so the size
is close to alpha, not exactly it: a reviewer measured 4.6% to 5.3% across 40 seeds at 999 copies (n = 17), closer
still at the default 9,999, and 3.3% to 6.7% at 19 copies. The statistic is the paired t, two-sided by
default.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

EXACT_MAX_TASKS = 16                   # up to 2^16 sign vectors: every one is used


def scan(D: np.ndarray, S: np.ndarray, signs: np.ndarray):
    """D: tasks x measures (NaN = missing); S: slices x tasks (0/1); signs: copies x tasks.
    Returns t (copies x measures x slices), n (measures x slices)."""
    M = ~np.isnan(D)
    Dz = np.where(M, D, 0.0)
    # t does not change with a column's scale. Only a column whose squares would overflow or underflow is rescaled,
    # so ordinary data keep the plain arithmetic: with discrete scores many copies tie the observed t exactly, and a
    # rescaled column rounds differently in the last bit, which breaks some of those ties.
    scale = np.abs(Dz).max(axis=0)
    odd = (scale > 1e100) | ((scale > 0) & (scale < 1e-100))
    Dz = Dz / np.where(odd, scale, 1.0)
    n = (M.T.astype(float) @ S.T)
    ss = ((Dz ** 2).T @ S.T)
    sums = np.einsum("kt,tm,st->kms", signs, Dz, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sums / n
        var = (ss - n * mean ** 2) / (n - 1)
        var = np.where(var < 1e-12 * np.maximum(ss / n, 1e-300), 0.0, var)
        t = mean / np.sqrt(var / n)
        t = np.where((var == 0) & (mean == 0), 0.0, t)
        t = np.where((var == 0) & (mean != 0), np.sign(mean) * np.inf, t)
    return t, n


def random_signs(n: int, copies: int, seed) -> np.ndarray:
    """The identity, then `copies` random sign vectors (seed: an int, a SeedSequence, or a list for one)."""
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    rng = np.random.default_rng(ss)
    return np.vstack([np.ones(n), np.where(rng.random((copies, n)) < 0.5, -1.0, 1.0)])


def all_signs(n: int) -> np.ndarray:
    """Every sign vector, the identity first."""
    return np.array([[1.0] * n] + [[-1.0 if b else 1.0 for b in bits]
                                   for bits in itertools.product((0, 1), repeat=n) if any(bits)])


def _finite(a: np.ndarray, name: str) -> None:
    if np.isinf(a).any():
        raise ValueError(f"{name} holds infinite values; give finite numbers (NaN for a missing value). An infinite "
                         "score has no paired t, and letting it through could make the test report anything")


def _p(stat: np.ndarray, exact: bool, copies: int) -> float:
    """The share of copies at least as extreme as the observed statistic (row 0). A NaN statistic counts against
    the observed one: a NaN observed statistic gives p = 1, and a NaN copy counts as at least as extreme."""
    obs = stat[0]
    if np.isnan(obs):
        return 1.0
    ge = np.where(np.isnan(stat), True, stat >= obs)
    return float(ge.mean()) if exact else float((1 + ge[1:].sum()) / (copies + 1))


def _per_task(x, name: str):
    """Per-task scores: a sequence of numbers (one run each) or of sequences (several runs; averaged within task),
    and each task's number of runs with a value."""
    if isinstance(x, dict):
        raise TypeError(f"{name} is a dict: pass one entry per task as a list (or array) in task order; a dict's keys "
                        "would be read as the scores")
    if hasattr(x, "to_numpy") and not isinstance(x, np.ndarray):   # a pandas DataFrame or Series: rows are tasks
        x = x.to_numpy()
    rows, runs = [], []
    for v in x:
        a = np.atleast_1d(np.asarray(v, dtype=float))
        _finite(a, name)
        a = a[~np.isnan(a)]
        rows.append(_mean(a))
        runs.append(len(a))
    if not rows:
        raise ValueError(f"{name} has no tasks")
    return np.array(rows), np.array(runs)


def _mean(v: np.ndarray) -> float:
    """The plain mean; only if its sum overflows, the mean rescaled by the largest |value| (the same number, rounded
    differently)."""
    if not len(v):
        return float("nan")
    with np.errstate(over="ignore"):
        m = float(np.mean(v))
    if np.isfinite(m):
        return m
    s = float(np.max(np.abs(v)))
    return s * float(np.mean(v / s))


def unequal_runs(runs_a, runs_b) -> str | None:
    """A warning when one version has more runs than the other on every task where their numbers differ, on at
    least ONE_SIGN_MIN tasks: averaging 1 run against 10 is not symmetric under a swap, and false positives follow."""
    from .data import ONE_SIGN_MIN
    diff = np.sign(np.asarray(runs_b) - np.asarray(runs_a))
    diff = diff[diff != 0]
    if len(diff) >= ONE_SIGN_MIN and abs(diff.sum()) == len(diff):
        more = "b" if diff[0] > 0 else "a"
        return (f"{more} has more runs than the other version on all {len(diff)} tasks where their numbers of runs "
                "differ. An average of many runs against one run is not symmetric when the versions are swapped (a "
                "single run is more extreme), so the test can detect a difference that is not there: give each "
                "version the same number of runs on each task")
    return None


@dataclass
class Comparison:
    difference: float          # mean over tasks of (B's average - A's average)
    p: float                   # the sign-flip p-value
    n_tasks: int               # tasks with a value for both versions
    t: float                   # the paired t
    exact: bool                # True: every sign vector was used

    def __str__(self):
        how = "exact, every sign flip" if self.exact else "random sign flips"
        return f"difference {self.difference:+.4g} over {self.n_tasks} tasks, p = {self.p:.4g} ({how}; t = {self.t:.3g})"


def compare(a, b, *, two_sided: bool = True, copies: int = 9999, seed=0) -> Comparison:
    """Is B different from A? `a` and `b` hold one entry per task, in the same task order: a score, or a list of
    scores from several runs (averaged within the task first). Tasks missing in either are dropped.

    The test swaps the versions per task: the paired t of the per-task differences is ranked among its sign-flipped
    copies. With 16 tasks or fewer every sign vector is used and p is exact; otherwise `copies` random ones (the seed
    fixes them, so the same data give the same p). One-sided (`two_sided=False`) asks whether B is higher.
    Use it for one question asked before looking, or to check one finding on fresh runs."""
    if not isinstance(copies, int) or copies < 1:
        raise ValueError("copies must be a positive integer")
    (A, ra), (B, rb) = _per_task(a, "a"), _per_task(b, "b")
    if len(A) != len(B):
        raise ValueError(f"a has {len(A)} tasks and b has {len(B)}: give one entry per task, in the same order")
    with np.errstate(over="ignore"):
        d = B - A
    over = int(np.sum(np.isinf(d)))
    if over:
        raise ValueError(f"B - A is beyond float64's range on {over} task{'s' if over > 1 else ''}: divide every "
                         "score by the same constant first")
    both = ~np.isnan(d)
    w = unequal_runs(ra[both], rb[both])
    if w:
        import warnings
        warnings.warn(w, UserWarning, stacklevel=2)
    d = d[both]
    n = len(d)
    if n < 2:
        raise ValueError("compare needs at least 2 tasks with a value for both versions")
    exact = n <= EXACT_MAX_TASKS
    signs = all_signs(n) if exact else random_signs(n, copies, seed)
    t, _ = scan(d[:, None], np.ones((1, n)), signs)
    t = t[:, 0, 0]
    stat = np.abs(t) if two_sided else t
    p = _p(stat, exact, copies)                     # at least 1 / 2^n (exact) or 1 / (copies + 1): never 0
    return Comparison(_mean(d), p, n, float(t[0]), exact)


def fixed_list(diffs, *, copies: int = 9999, seed=0) -> dict:
    """Several cells fixed in advance. `diffs`: {name: per-task differences (B - A), NaN for missing}, all over the
    same tasks in the same order (or a tasks x cells array). Returns, per cell, the mean difference, the paired t,
    its plain two-sided p (t distribution) and its maxT-adjusted p: the share of sign-flipped copies whose largest |t|
    over all cells reaches it. A cell with adjusted p <= 0.05 is certified, and the chance that any certified cell
    is a false one is at most 5%. Every cell needs at least 2 tasks with a value (fewer is refused)."""
    from scipy import stats
    if not isinstance(copies, int) or copies < 1:
        raise ValueError("copies must be a positive integer")
    if isinstance(diffs, dict):
        names = list(diffs)
        if not names:
            raise ValueError("fixed_list needs at least one cell")
        cols = [np.atleast_1d(np.asarray(diffs[k], dtype=float)) for k in names]
        flat = [k for k, c in zip(names, cols) if c.ndim != 1]
        if flat:
            raise ValueError(f"each cell is one difference per task (a 1-D sequence); {flat} are not. Average a "
                             "version's runs within each task first")
        lengths = {k: len(c) for k, c in zip(names, cols)}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"every cell must cover the same tasks, in the same order (NaN where a task is not in "
                             f"the cell); lengths: {lengths}")
        D = np.column_stack(cols)
    else:
        D = np.asarray(diffs, dtype=float)
        if D.ndim != 2 or D.size == 0:
            raise ValueError("give a dict {cell name: per-task differences} or a 2-D array, tasks x cells")
        names = [f"c{i + 1}" for i in range(D.shape[1])]
    bad = [k for i, k in enumerate(names) if np.isinf(D[:, i]).any()]
    if bad:
        raise ValueError(f"cells {bad} hold infinite values; give finite numbers (NaN for a missing task). An "
                         "infinite difference has no paired t, and letting it through could certify any cell")
    from .data import one_sign_columns
    import warnings
    for _, text in one_sign_columns(D, names):
        warnings.warn(text.replace("column", "cell", 1), UserWarning, stacklevel=2)
    few = [k for i, k in enumerate(names) if (~np.isnan(D[:, i])).sum() < 2]
    if few:
        raise ValueError(f"cells with fewer than 2 tasks have no t: {few}; leave them out of the list")
    n_tasks = D.shape[0]
    signs = random_signs(n_tasks, copies, seed)
    t, n = scan(D, np.ones((1, n_tasks)), signs)
    t, n = t[:, :, 0], n[:, 0]
    at = np.abs(t)
    mx = np.where(np.isnan(at), np.inf, at).max(axis=1)   # a NaN in a copy counts as the most extreme value
    out = {}
    for i, k in enumerate(names):
        col = D[:, i][~np.isnan(D[:, i])]
        obs = at[0, i]
        nan = bool(np.isnan(obs))                   # a NaN observed t is never certified
        out[k] = {"difference": _mean(col), "n_tasks": int(n[i]),
                  "t": float(t[0, i]), "p": 1.0 if nan else float(2 * stats.t.sf(obs, max(n[i] - 1, 1))),
                  "p_adjusted": 1.0 if nan else float((1 + (mx[1:] >= obs).sum()) / (copies + 1))}
    return out
