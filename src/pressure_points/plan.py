"""Is the eval big enough? The smallest gain a paired test would detect half the time, and what a target gain needs.

    plan(n_tasks, sd=...)              differences on a continuous score, with this spread across tasks
    plan(n_tasks, disagreement=...)    pass/fail scores: the share of tasks on which the two versions disagree

Assumptions (the numbers are only as good as these):
- the test is `compare`'s: the paired t of per-task differences, two-sided at `alpha` unless `two_sided=False`;
- tasks are independent, and the differences are close enough to normal that the t distribution describes the
  paired t (fine for a few dozen tasks or more; with heavy tails, simulate instead);
- with 16 tasks or fewer `compare` uses every sign flip, so its p moves in steps of 1/2^n and the t distribution
  overstates its power. There the plan gives inf when no p at or below `alpha` is possible (5 tasks or fewer,
  two-sided at 0.05); up to 12 tasks it simulates the exact test on normal differences (2,000 draws, a fixed seed);
  from 13 to 16 tasks it uses the t distribution, a little optimistic;
- `sd` is the standard deviation of one task's difference (B minus A), and does not change with the gain;
- pass/fail: a difference is +1, 0 or -1, and on such data `compare`'s test is exactly a two-sided sign test on the
  tasks where the versions disagree (McNemar's test). The plan uses that exact binomial test, averaged over the
  number of disagreements, which is Binomial(n_tasks, disagreement); the disagreement rate is taken not to change
  with the gain (the test is discrete, so the gain it can detect moves in small steps with n);
- "detected half the time": the true gain equals the test's critical value, so the observed t lands above it about
  half the time (`power` sets another target, using the normal quantile);
- reruns: averaging r runs of each version per task divides the spread by sqrt(r) only if all of it is run-to-run
  noise. When tasks really differ in how much they gain, reruns help less, so the reruns figure is a lower bound on
  what is needed; more tasks always help.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import stats


@dataclass
class Plan:
    n_tasks: int
    smallest_gain: float              # detected half the time (or with `power`) at `alpha`
    target: float | None
    tasks_needed: int | None          # tasks for the target gain, at the same spread
    reruns_needed: int | None         # runs per version per task for the target gain on these tasks (a lower bound)
    alpha: float
    power: float
    why: str = ""                     # when smallest_gain is inf: why

    def __str__(self):
        s = (f"with {self.n_tasks} tasks, the smallest gain detected {self.power:.0%} of the time at "
             f"{self.alpha:g} is {self.smallest_gain:.4g}")
        if self.target is not None:
            runs = "run" if self.reruns_needed == 1 else "runs"
            if math.isinf(self.reruns_needed):
                s += (f"; a gain of {self.target:.4g} needs about {self.tasks_needed} tasks (reruns on these "
                      f"{self.n_tasks} cannot help)")
            else:
                s += (f"; a gain of {self.target:.4g} needs about {self.tasks_needed} tasks, or at least "
                      f"{self.reruns_needed} {runs} of each version per task on these {self.n_tasks}")
        if math.isinf(self.smallest_gain):
            s += f" ({self.why})" if self.why else ""
        return s


def _k(n: int, alpha: float, power: float, two_sided: bool) -> float:
    c = stats.t.ppf(1 - alpha / (2 if two_sided else 1), max(n - 1, 1))
    return c + stats.norm.ppf(power)


def _sign_test_gain(n: int, q: float, alpha: float, power: float, two_sided: bool) -> float:
    """Pass/fail: the gain detected `power` of the time by the exact sign test on the disagreements, whose number m is
    Binomial(n, q); B wins each disagreement with probability (q + gain) / (2 q)."""
    import numpy as np
    m = np.arange(1, n + 1)
    w = stats.binom.pmf(m, n, q)
    tails = 2 if two_sided else 1
    u = stats.binom.isf(alpha / tails, m, 0.5) + 1            # the fewest wins out of m that are detected
    ok = u <= m
    if not ok.any():
        return math.inf

    def detect(pw):
        up = np.where(ok, stats.binom.sf(u - 1, m, pw), 0.0)
        down = np.where(ok, stats.binom.cdf(m - u, m, pw), 0.0) if two_sided else 0.0
        return float((w * (up + down)).sum())
    if detect(1.0) < power:
        return math.inf
    lo, hi = 0.5, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if detect(mid) < power else (lo, mid)
    return q * (2 * hi - 1)


SIMULATE_MAX_TASKS = 12


def _exact_gain(n: int, sd: float, alpha: float, power: float, two_sided: bool) -> float:
    """Continuous, few tasks: the gain at which compare's exact sign-flip test, on normal differences, is detected
    `power` of the time (simulated, common random numbers, a fixed seed)."""
    import numpy as np
    from .fixed import all_signs
    tails = 2 if two_sided else 1
    if tails / 2 ** n > alpha:
        return math.inf
    S = all_signs(n)                                   # 2^n x n, the identity first
    z = np.random.default_rng(20261224).standard_normal((2000, n))

    def detect(g):
        d = g + z                                      # in units of sd: t does not depend on the scale
        mean = d @ S.T / n                             # sims x 2^n
        ss = (d * d).sum(axis=1, keepdims=True)
        var = np.maximum((ss - n * mean * mean) / (n - 1), 1e-300)
        t = mean / np.sqrt(var / n)
        stat = np.abs(t) if two_sided else t
        p = (stat >= stat[:, :1] - 1e-12).mean(axis=1)
        return float((p <= alpha).mean())
    lo, hi = 0.0, 1.0
    while detect(hi) < power:
        lo, hi = hi, hi * 2
        if hi > 1e6:
            return math.inf
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if detect(mid) < power else (lo, mid)
    return hi * sd


def _gain(n: int, sd, q, alpha, power, two_sided) -> float:
    if q is not None:
        return _sign_test_gain(n, q, alpha, power, two_sided)
    if n <= SIMULATE_MAX_TASKS:
        return _exact_gain(n, sd, alpha, power, two_sided)
    return _k(n, alpha, power, two_sided) * sd / math.sqrt(n)


def plan(n_tasks: int, *, sd: float | None = None, disagreement: float | None = None, target: float | None = None,
         alpha: float = 0.05, power: float = 0.5, two_sided: bool = True) -> Plan:
    """The smallest gain `compare` would detect `power` of the time (half, by default) at `alpha` with `n_tasks`
    tasks, given the spread of the per-task differences (`sd`) or, for pass/fail scores, the share of tasks on which
    the versions disagree (`disagreement`). With `target`, also the tasks needed, and the runs per version per task
    needed on these tasks (a lower bound), assuming each task's difference comes from one run of each version.
    `smallest_gain` is inf when no gain can be detected `power` of the time (`why` says why), and then
    `reruns_needed` is inf too. Assumptions: below."""
    if (sd is None) == (disagreement is None):
        raise ValueError("give one of sd (continuous scores) or disagreement (pass/fail scores)")
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 2:
        raise ValueError("n_tasks must be an integer, at least 2")
    if sd is not None and sd <= 0:
        raise ValueError("sd must be positive")
    if disagreement is not None and not 0 < disagreement <= 1:
        raise ValueError("disagreement is a share of tasks, in (0, 1]")
    g = float(_gain(n_tasks, sd, disagreement, alpha, power, two_sided))
    need = reruns = None
    if target is not None:
        if target <= 0 or (disagreement is not None and target >= disagreement):
            raise ValueError("target must be positive (and below the disagreement rate for pass/fail)")
        var = sd * sd if sd is not None else disagreement - target * target
        need = 2
        while not _gain(need, sd, disagreement, alpha, power, two_sided) <= target:
            need += 1 if need < 1000 else max(1, need // 100)
        if math.isinf(g):
            reruns = math.inf                   # no number of reruns helps when these tasks cannot reach alpha
        else:
            k = _k(n_tasks, alpha, power, two_sided)
            reruns = max(1, math.ceil((k * k * var / (target * target)) / n_tasks))
    why = ""
    if math.isinf(g):
        tails = 2 if two_sided else 1
        if disagreement is None or tails / 2 ** n_tasks > alpha:
            why = "with so few tasks no p-value can reach alpha"
        else:
            why = (f"with {n_tasks} tasks and a disagreement rate of {disagreement:g}, too few tasks disagree for "
                   f"the test to reach alpha {power:.0%} of the time, whatever the gain")
    return Plan(n_tasks, g, target, need, reruns, alpha, power, why)


plan.__doc__ += "\n\n" + __doc__[__doc__.index("Assumptions"):]
