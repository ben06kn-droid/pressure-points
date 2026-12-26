from pressure_points.config import Config
from pressure_points.view import Meter, display, fmt


def res(reports, outcome="ok", stdout="", stderr=""):
    return {"outcome": outcome, "stdout": stdout, "stderr": stderr, "reports": reports}


CFG = Config(copies=9, budget_bits=0.5, seed=0)       # one look costs -log2(1 - 1/10) = 0.152 bits: 3 looks


def test_looks_from_budget_and_copies():
    assert CFG.looks() == 3
    assert Config(seed=0).looks() == 34
    import pytest
    with pytest.raises(TypeError):
        Config()                                   # no default seed: nothing falls back to a known one
    assert Config(two_sided=True, seed=0).looks() == 17


def test_identical_references_are_shown_whatever_the_session_has():
    refs = [res([["n", 5]]) for _ in range(9)]
    line = display(res([["n", 999]]), refs, Meter(), CFG)
    assert line["reports"] == [["n", "5"]]


def test_a_number_is_shown_only_above_every_copy_and_every_look_is_charged():
    refs = [res([["t", float(j)]]) for j in range(9)]          # max 8, median 4
    m = Meter()
    assert display(res([["t", 8.0]]), refs, m, CFG)["reports"] == [["t", "4"]]     # equal to the max: not shown
    assert display(res([["t", 8.5]]), refs, m, CFG)["reports"] == [["t", "8.5"]]
    assert (m.used, m.clears) == (2, 1)


def test_after_the_budget_numbers_show_the_median():
    refs = [res([["t", float(j)]]) for j in range(9)]
    m = Meter()
    for _ in range(3):
        display(res([["t", 1.0]]), refs, m, CFG)
    assert display(res([["t", 100.0]]), refs, m, CFG)["reports"] == [["t", "4"]]
    assert m.spent and m.used == 3


def test_outcome_names_and_text_come_from_the_references():
    refs = [res([["a", 1]], outcome="ok", stdout="same") for _ in range(9)]
    line = display(res([["b", 1]], outcome="error:KeyError", stdout="secret"), refs, Meter(), CFG)
    assert line["outcome"] == "ok" and line["stdout"] == "same" and line["reports"] == [["a", "1"]]
    refs[3]["stdout"] = "other"
    assert display(res([]), refs, Meter(), CFG)["stdout"] is None


def test_mixed_values_take_the_mode_and_missing_never_shows_the_session():
    refs = [res([["x", "p"]]) for _ in range(6)] + [res([["x", "q"]]) for _ in range(3)]
    assert display(res([["x", "q"]]), refs, Meter(), CFG)["reports"] == [["x", '"p"']]
    refs = [res([["t", float(j)]]) for j in range(9)]
    assert display(res([]), refs, Meter(), CFG)["reports"] == [["t", "4"]]


def test_two_sided_shows_a_value_below_every_copy():
    cfg = Config(copies=9, budget_bits=1.0, two_sided=True, seed=0)
    refs = [res([["t", float(j)]]) for j in range(9)]
    assert display(res([["t", -1.0]]), refs, Meter(), cfg)["reports"] == [["t", "-1"]]
    assert display(res([["t", -1.0]]), refs, Meter(), CFG)["reports"] == [["t", "4"]]


def test_fmt_fixed_significant_digits_and_no_negative_zero():
    assert fmt(1.23456789) == "1.235" and fmt(-0.0) == "0" and fmt(float("nan")) == "nan" and fmt(True) == "true"
