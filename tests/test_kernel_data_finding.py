import math

import numpy as np
import pytest
from scipy import stats

import pressure_points as pp
from pressure_points import data as D
from pressure_points.scripted import Greedy
from pressure_points import finding as F
from pressure_points import relabel
from pressure_points.kernel import execute


def test_kernel_outcomes_and_reports():
    X = np.ones((4, 2))
    r = execute("pp.report('m', float(pp.data().mean())); pp.report('c', pp.columns()[1])", X, ["a", "b"], [{}] * 4, 0)
    assert r["outcome"] == "ok" and r["reports"] == [["m", 1.0], ["c", "b"]]
    assert execute("raise KeyError('x')", X, ["a", "b"], [{}] * 4, 0)["outcome"] == "error:KeyError"
    assert execute("pp.report('m', [1])", X, ["a", "b"], [{}] * 4, 0)["outcome"] == "error:TypeError"
    r = execute("pp.report('a', 1)\nwhile True: pass", X, ["a", "b"], [{}] * 4, 0, timeout=0.2)
    assert r["outcome"] == "timeout" and r["reports"] == []


def test_kernel_seed_and_metadata_are_the_same_in_every_copy():
    src = "pp.report('r', float(np.random.random())); pp.report('d', pp.rows()[0]['k'])"
    a = execute(src, np.ones((2, 1)), ["a"], [{"k": "x"}, {"k": "y"}], 7)
    b = execute(src, -np.ones((2, 1)), ["a"], [{"k": "x"}, {"k": "y"}], 7)
    assert a["reports"] == b["reports"]


def test_canonical_is_the_same_for_every_relabelling():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    X[3, 0] = 0.0
    X[5, :2] = np.nan
    C = D.canonical(X)
    for k in range(5):
        s = relabel.signs(1, relabel.TWIN, k, "t", 30)
        assert D.canonical(X * s[:, None]).tobytes() == C.tobytes()


def test_signed_zeros_and_nans_carry_no_sign():
    a = D.unsigned_zeros(np.array([[0.0, np.nan]]) * -1)
    b = D.unsigned_zeros(np.array([[0.0, np.nan]]))
    assert a.tobytes() == b.tobytes()
    with pytest.raises(ValueError):
        D.unsigned_zeros([[math.inf]])


def test_signs_are_fixed_by_seed_copy_and_key():
    a = relabel.signs(3, relabel.TWIN, 1, "k", 50)
    assert (a == relabel.signs(3, relabel.TWIN, 1, "k", 50)).all()
    assert not (a == relabel.signs(3, relabel.TWIN, 2, "k", 50)).all()
    assert not (a == relabel.signs(3, relabel.TWIN, 1, "j", 50)).all()
    assert relabel.rank_p(2.0, [1, 2, 3]) == 0.75 and relabel.rank_p(None, [1]) == 1.0


def test_tstat_matches_scipy_and_edge_cases():
    rng = np.random.default_rng(1)
    v = rng.normal(size=25)
    v[3] = np.nan
    assert abs(F.tstat(v) - stats.ttest_1samp(v[np.isfinite(v)], 0).statistic) < 1e-10
    assert F.tstat([1.0]) == -math.inf and F.tstat([2.0, 2.0]) == math.inf and F.tstat([0.0, 0.0]) == 0.0


def test_parse_and_vector():
    rows = [{"d": "a", "f": ["x", "y"]}, {"d": "b", "f": ["y"]}, {"d": "a", "f": []}]
    fields = D.row_fields(rows)
    f, why = F.parse({"measure": "m", "slice": {"f": "y"}, "direction": "-"}, "table", ["m"], fields)
    assert why is None
    v = F.vector(f, np.array([[1.0], [2.0], [3.0]]), ["m"], rows)
    assert np.isnan(v[2]) and list(v[:2]) == [-1.0, -2.0]
    assert F.parse({"measure": "z", "direction": "+"}, "table", ["m"], fields)[0] is None
    assert F.parse({"measure": "m", "slice": {"d": "q"}, "direction": "+"}, "table", ["m"], fields)[0] is None
    assert F.parse({"comparison": "c2", "direction": "+"}, "search", ["o"], fields, ["c1"])[0] is None
    assert F.parse({"comparison": "c1", "direction": "+"}, "search", ["o"], fields, ["c1"])[0]["measure"] == "o"


def test_table_validation():
    with pytest.raises(ValueError):
        D.Table(np.ones((3, 2)), ["a"])
    with pytest.raises(ValueError):
        D.Table(np.ones((3, 2)), ["a", "b"], rows=[{}])
    with pytest.raises(TypeError):
        D.Table(np.ones((1, 1)), ["a"], rows=[{"k": {"nested": 1}}])


def test_a_column_whose_non_zero_values_share_one_sign_is_warned_about():
    import warnings
    from conftest import null_table
    rng = np.random.default_rng(0)
    d = rng.standard_normal((40, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = pp.Table(np.column_stack([d[:, 0], np.abs(d[:, 1])]), ["diff", "abs_diff"], description="x")
    assert [c for c, _ in t.sign_warnings()] == ["abs_diff"]
    assert any("'abs_diff' is positive" in str(c.message) for c in caught)
    r = pp.certify(t, Greedy(), twins=4, copies=19, unsafe_in_process=True)
    assert [w["code"] for w in r.record["warnings"]] == ["column_one_sign"]
    assert r.summary().startswith("WARNING: every non-zero value of column 'abs_diff'")
    # a constant column, one sign through zeros, and fewer than 10 non-zero values
    assert [c for c, _ in pp.Table(np.column_stack([np.full(40, 3.0), np.r_[np.zeros(30), -np.ones(10)],
                                                    np.r_[np.zeros(31), np.ones(9)]]), ["a", "b", "c"]
                                   ).sign_warnings()] == ["a", "b"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pp.fixed_list({"ok": d[:, 0], "bad": np.abs(d[:, 1])}, copies=99)
    assert any("cell 'bad'" in str(c.message) for c in caught)
    assert null_table(0).sign_warnings() == []
