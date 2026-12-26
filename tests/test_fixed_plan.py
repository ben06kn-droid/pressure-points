"""pp.compare, pp.fixed_list and pp.plan.

compare and fixed_list are built on the fixed-list code: with the same sign flips they must give the example's
fixed_list.py p-values exactly. plan is checked against simulation: at the smallest gain it reports, compare must
detect between 44% and 56% of 2,000 simulated evals (bands written before the first run).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pressure_points as pp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "liveclawbench"))
import fixed_list as FL  # noqa: E402


def only_all_slice(n):
    """Task metadata under which the example's fixed list has one slice, "all"."""
    return pd.DataFrame({"domain": [f"d{i}" for i in range(n)], "difficulty": ["X"] * n, "factors": [""] * n})


def test_compare_matches_fixed_list_with_one_measure():
    rng = np.random.default_rng(1)
    for idx, shift in enumerate([0.0, 0.2, 0.5]):
        a = rng.normal(size=(60, 3))                       # 60 tasks, 3 runs each
        b = rng.normal(size=(60, 3)) + shift
        d = b.mean(axis=1) - a.mean(axis=1)
        res, _ = FL.compare("x", "same", d[:, None], only_all_slice(60), idx, copies=999)
        c = pp.compare(a, b, copies=999, seed=[FL.ROOT, idx])
        assert c.p == res["gate_p"] and c.n_tasks == 60 and np.isclose(c.difference, d.mean())


def test_fixed_list_matches_the_example_maxT():
    rng = np.random.default_rng(2)
    D = rng.normal(size=(50, 4)) + np.array([0, 0, 0.6, 0])
    res, cells = FL.compare("x", "same", D, only_all_slice(50), 7, copies=999)
    out = pp.fixed_list({f"m{i}": D[:, i] for i in range(4)}, copies=999, seed=[FL.ROOT, 7])
    for i, cell in enumerate(cells):
        assert out[f"m{i}"]["p_adjusted"] == cell["p_gate_adjusted"] and np.isclose(out[f"m{i}"]["t"], cell["t"])
        assert np.isclose(out[f"m{i}"]["p"], cell["p"])


def test_compare_is_exact_for_few_tasks_and_handles_missing_runs():
    c = pp.compare([0, 0, 0, 0, 0, 0], [1, 2, 1.5, 3, 2.5, 1])          # every difference positive
    assert c.exact and c.p == 2 / 64                                    # all + and all - are as extreme
    assert pp.compare([0] * 6, [1, 2, 1.5, 3, 2.5, 1], two_sided=False).p == 1 / 64
    c = pp.compare([[0, np.nan], [1], [0, 0], [np.nan]], [[1, 1], [2], [0.5, 1.5], [3]])
    assert c.n_tasks == 3 and np.isclose(c.difference, (1 + 1 + 1) / 3)


def test_plan_matches_simulation_for_continuous_and_pass_fail_scores():
    rng = np.random.default_rng(3)
    n, sims = 50, 2000
    g = pp.plan(n, sd=1.0).smallest_gain
    det = sum(pp.compare(np.zeros(n), rng.normal(g, 1.0, n), copies=999, seed=s).p <= 0.05 for s in range(sims))
    print(f"\nplan, continuous: gain {g:.4f}, detected {det} of {sims} (band 880..1120)")
    assert 0.44 * sims <= det <= 0.56 * sims
    n, q = 100, 0.3
    g = pp.plan(n, disagreement=q).smallest_gain
    probs = [(q + g) / 2, (q - g) / 2, 1 - q]
    det = 0
    for s in range(sims):
        d = rng.choice([1.0, -1.0, 0.0], size=n, p=probs)
        det += pp.compare(np.zeros(n), d, copies=999, seed=s).p <= 0.05
    print(f"plan, pass/fail: gain {g:.4f}, detected {det} of {sims} (band 880..1120)")
    assert 0.44 * sims <= det <= 0.56 * sims


def test_plan_tasks_and_reruns_for_a_target():
    p = pp.plan(50, sd=1.0, target=0.2)
    assert pp.plan(p.tasks_needed, sd=1.0).smallest_gain <= 0.2 < pp.plan(p.tasks_needed - 1, sd=1.0).smallest_gain
    assert pp.plan(50, sd=1.0 / np.sqrt(p.reruns_needed)).smallest_gain <= 0.2      # if all spread is run noise
    assert "needs about" in str(p)


def test_plan_is_right_with_few_tasks_where_compare_is_exact():
    """Added 24 Dec after a fresh user found plan(5) and plan(6) optimistic. Same band, written before the first run:
    at plan's gain, compare detects 880 to 1,120 of 2,000 simulated evals, at 6 and at 8 tasks; with 5 tasks
    (smallest two-sided p 0.0625) the plan says inf."""
    assert pp.plan(5, sd=1.0).smallest_gain == float("inf")
    assert "no p-value can reach alpha" in str(pp.plan(5, sd=1.0))
    assert pp.plan(5, sd=1.0, two_sided=False).smallest_gain < float("inf")
    rng = np.random.default_rng(11)
    for n in (6, 8):
        g = pp.plan(n, sd=0.3).smallest_gain
        sims = 2000
        det = sum(pp.compare(np.zeros(n), rng.normal(g, 0.3, n)).p <= 0.05 for _ in range(sims))
        print(f"\nplan, {n} tasks: gain {g:.4f}, detected {det} of {sims} (band 880..1120)")
        assert 0.44 * sims <= det <= 0.56 * sims


def test_fixed_list_refuses_cells_without_a_t():
    """Added 24 Dec: a cell with fewer than 2 values made every cell's adjusted p the floor (a fresh user's find)."""
    import pytest
    rng = np.random.default_rng(5)
    cells = {f"c{i}": rng.normal(0, 1, 30) for i in range(5)}
    for bad in (np.full(30, np.nan), np.r_[1.0, np.full(29, np.nan)]):
        with pytest.raises(ValueError, match="fewer than 2 tasks"):
            pp.fixed_list({**cells, "empty": bad})
    with pytest.raises(ValueError, match="same tasks"):
        pp.fixed_list({"x": np.zeros(30), "y": np.zeros(10)})
    with pytest.raises(ValueError, match="at least one cell"):
        pp.fixed_list({})
    res = pp.fixed_list(cells)
    assert all(v["p_adjusted"] > 0.05 for v in res.values())     # null cells, this seed: none certified


def test_fixed_list_refuses_a_cell_of_runs_and_plan_says_when_reruns_cannot_help():
    """Added 25 Dec from a fresh user's finds: a tasks x runs cell was read as several cells; plan gave finite reruns
    where no p can reach alpha, and gave the wrong reason for a pass/fail inf."""
    import math
    import pytest
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="1-D"):
        pp.fixed_list({"a": rng.normal(0, 1, (10, 3)), "b": rng.normal(0, 1, 10)})
    p = pp.plan(5, sd=1.0, target=0.3)
    assert math.isinf(p.smallest_gain) and math.isinf(p.reruns_needed) and "cannot help" in str(p)
    assert "no p-value can reach alpha" in str(p)
    q = pp.plan(10, disagreement=0.3)
    assert math.isinf(q.smallest_gain) and "too few tasks disagree" in str(q)
    assert type(pp.plan(13, sd=1.0).smallest_gain) is float
    with pytest.raises(ValueError, match="integer"):
        pp.plan(30.5, sd=1.0)
    with pytest.raises(ValueError, match="copies"):
        pp.compare([0, 1, 2], [1, 2, 3], copies=0)
    assert "Assumptions" in pp.plan.__doc__


def test_compare_and_fixed_list_refuse_infinite_values():
    import pytest
    with pytest.raises(ValueError, match="infinite"):
        pp.compare([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, np.inf, 3.0])
    with pytest.raises(ValueError, match="infinite"):
        pp.compare([[0.0, 1.0], [2.0, 3.0], [1.0, 1.0]], [[0.0, -np.inf], [2.0, 3.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="infinite"):
        pp.fixed_list({"a": [1.0, 2.0, 3.0], "b": [1.0, np.inf, 3.0]})


def test_huge_values_give_a_finite_t_and_p_is_never_zero():
    rng = np.random.default_rng(3)
    for scale in (1.0, 1e150, 1e300, 1e-300):
        a = rng.standard_normal(30) * scale
        b = rng.standard_normal(30) * scale
        for n in (5, 30):                          # exact and random sign flips
            r = pp.compare(a[:n], b[:n], two_sided=False, copies=999, seed=1)
            assert np.isfinite(r.t) and r.p > 0
        out = pp.fixed_list({"x": (b - a), "y": (a - b) / 3}, copies=999, seed=1)
        assert all(np.isfinite(v["t"]) and v["p_adjusted"] > 0 for v in out.values())
    from pressure_points.finding import tstat
    assert np.isfinite(tstat(np.array([1e300, -1e300, 2e300, 5e299])))


def test_a_nan_statistic_never_counts_in_the_observed_result_s_favour():
    from pressure_points import fixed, relabel
    assert fixed._p(np.array([np.nan, 1.0, 2.0]), True, 2) == 1.0
    assert fixed._p(np.array([1.0, np.nan, 0.0, 0.0]), False, 3) == 0.5      # (1 + the NaN copy) / 4
    assert relabel.rank_p(1.0, [float("nan"), 0.0, 0.0]) == 0.5               # the NaN twin counts as beating it
    assert relabel.rank_p(float("nan"), [0.0, 0.0]) == 1.0


def test_compare_refuses_a_difference_beyond_float64_and_averages_huge_runs():
    import pressure_points as pp
    with pytest.raises(ValueError, match="beyond float64's range"):
        pp.compare([-1.7e308] * 3, [1.7e308] * 3)
    c = pp.compare([[1.5e308, 1.5e308, 1e308], [1, 2], [3, 4]], [[1.4e308, 1.5e308, 1e308], [2, 2], [3, 5]])
    assert c.n_tasks == 3 and np.isfinite(c.difference)


def test_compare_warns_when_one_version_has_more_runs_on_every_task():
    """Second audit round, angle 4: 1 run against 10 on a hard pass/fail eval gave 26% false positives."""
    import warnings
    import pressure_points as pp
    rng = np.random.default_rng(0)
    with pytest.warns(UserWarning, match="more runs"):
        pp.compare([[float(rng.random() < .1)] for _ in range(12)], [list(rng.random(10) < .1) for _ in range(12)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pp.compare([[1, 2]] * 12, [[1, np.nan]] + [[1, 2]] * 11)      # a run lost at random: no warning


def test_compare_reads_a_dataframe_by_rows_refuses_a_dict_and_reports_a_finite_difference():
    """Third audit round, angle 4."""
    import pressure_points as pp
    rng = np.random.default_rng(3)
    a, b = rng.random((30, 3)), rng.random((30, 3)) + 0.5
    assert pp.compare(pd.DataFrame(a), pd.DataFrame(b)).p == pp.compare(a, b).p
    with pytest.raises(TypeError, match="dict"):
        pp.compare({i: x for i, x in enumerate(a[:, 0])}, list(b[:, 0]))
    c = pp.compare([0.0] * 20, [1.5e308] * 10 + [1.2e308] * 10)
    assert np.isfinite(c.difference)
    assert np.isfinite(pp.fixed_list({"x": [1.5e308] * 10 + [1.2e308] * 10})["x"]["difference"])


def test_ordinary_data_keep_the_plain_arithmetic():
    # Only a column whose squares would overflow or underflow is rescaled. Rescaling an ordinary column rounds t
    # differently in the last bit, and with discrete scores that breaks exact ties between the observed t and its
    # copies: the LiveClawBench fixed list moved four maxT p-values by up to 0.004 that way.
    from pressure_points.fixed import random_signs, scan
    rng = np.random.default_rng(7)
    D = rng.integers(-3, 4, size=(134, 12)) / 4.0       # pass rates over 4 runs: a column's largest |value| is not 1
    D[rng.random(D.shape) < 0.05] = np.nan
    S = np.ones((1, 134))
    signs = random_signs(134, 999, 0)
    t, n = scan(D, S, signs)
    M = ~np.isnan(D)
    Dz = np.where(M, D, 0.0)
    nn = (M.T.astype(float) @ S.T)
    ss = ((Dz ** 2).T @ S.T)
    sums = np.einsum("kt,tm,st->kms", signs, Dz, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sums / nn
        var = (ss - nn * mean ** 2) / (nn - 1)
        var = np.where(var < 1e-12 * np.maximum(ss / nn, 1e-300), 0.0, var)
        plain = mean / np.sqrt(var / nn)
    assert np.array_equal(t, plain)
    d = rng.standard_normal(40)
    assert pp.compare(np.zeros(40), d, copies=99).difference == float(np.mean(d))
    assert pp.fixed_list({"x": d}, copies=99)["x"]["difference"] == float(np.mean(d))
