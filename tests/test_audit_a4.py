"""Tests the first audit round's angle-4 auditor proposed (edge values), adapted to the fixes."""
import math

import numpy as np
import pytest

import pressure_points as pp
from pressure_points import data as D
from pressure_points import finding as F
from pressure_points import relabel


def _bits(rng, pool, shape):
    X = rng.choice(pool, size=shape)
    b = X.view(np.uint64).copy()
    nan = np.isnan(X)
    b[nan] ^= rng.integers(0, 2 ** 20, size=nan.sum()).astype(np.uint64)          # NaN payloads
    b[nan] |= rng.integers(0, 2, size=nan.sum()).astype(np.uint64) << np.uint64(63)  # NaN sign bits
    return b.view(np.float64)


def test_canonical_is_byte_identical_for_edge_values():
    rng = np.random.default_rng(240000)
    pools = [np.array([0.0, -0.0, np.nan, 1.0, -1.0]), np.array([5e-324, -5e-324, 1e-310, 0.0, -0.0]),
             np.array([1.7e308, -1.7e308, np.nan, 0.0, 2.0]), np.array([1, -1, 0, 2, -2], float)]
    for trial in range(400):
        X = _bits(rng, pools[trial % 4], (int(rng.integers(1, 7)), int(rng.integers(1, 4))))
        C = D.canonical(X)
        for _ in range(3):
            s = rng.choice([-1.0, 1.0], size=X.shape[0])
            assert D.canonical(D.unsigned_zeros(X * s[:, None])).tobytes() == C.tobytes()


def test_table_and_twins_carry_no_zero_sign_or_nan_payload():
    X = np.array([[-0.0, -np.nan], [np.round(-0.3), 1.0],
                  [np.frombuffer(np.uint64(0x7FF8000000000BAD).tobytes(), np.float64)[0], -2.0]])
    v = pp.Table(X, ["a", "b"]).values
    canon_nan = np.array([np.nan]).view(np.uint64)[0]
    for k in (v, D.unsigned_zeros(v * np.array([-1.0, 1.0, -1.0])[:, None])):
        assert not np.signbit(k[k == 0]).any()
        assert (k.view(np.uint64)[np.isnan(k)] == canon_nan).all()


def test_score_order_has_nan_and_ties_at_the_bottom_for_the_real_session():
    assert relabel.rank_p(math.nan, [-math.inf] * 19) == 1.0          # a NaN real score never wins
    assert relabel.rank_p(math.inf, [math.inf] + [0.0] * 18) == 0.1   # a tie at +inf counts against it
    assert relabel.rank_p(0.0, [-1.0] * 19) == 0.05                   # p alone can be 0.05 at score 0 ...
    assert F.tstat([1.0]) == -math.inf and F.tstat([0.0, 0.0]) == 0.0  # ... the "score > 0" rule refuses it
    assert F.tstat([1e155, 1e155, 1e155, -1e155]) == pytest.approx(1.0)  # rescaled: no overflow, the true t
    assert relabel.rank_p(1.0, [math.nan] + [0.0] * 18) == 0.1        # a NaN twin counts as beating the real


def test_tstat_is_scale_free_away_from_overflow():
    v = np.array([0.3, -1.2, 0.8, 0.5, -0.1])
    t = F.tstat(v)
    for s in (1e-150, 1e-100, 1e100, 1e150):
        assert F.tstat(v * s) == pytest.approx(t, rel=1e-9)


def test_compare_does_not_detect_on_an_inf_score():
    rng = np.random.default_rng(0)
    a, b = list(rng.normal(10, 2, 30)), list(rng.normal(10, 2, 30))
    b[7] = math.inf                                   # one timed-out run in B, A and B the same system
    try:
        r = pp.compare(a, b, two_sided=False)
    except ValueError:
        return                                        # refusing inf is a fix
    assert r.p > 0.05
    r = pp.compare(a[:12], b[:12])
    assert r.p > 0                                    # an exact sign-flip p is never 0


def test_fixed_list_inf_cell_does_not_certify_the_others():
    rng = np.random.default_rng(1)
    lat = rng.normal(size=40)
    lat[3] = math.inf
    try:
        out = pp.fixed_list({"score": rng.normal(size=40) * 0.01, "lat": lat}, copies=999)
    except ValueError:
        return
    assert out["score"]["p_adjusted"] > 0.05


@pytest.mark.xfail(reason="a4: a program can tell its own run (a batch of 1) from a reference copy; not hidden, "
                          "since that is not cheap: docs/theory.md section 3 claims no cost bound against it, and "
                          "the level does not depend on it", strict=True)
def test_own_run_cannot_tell_itself_from_a_reference():
    from pressure_points.sandbox import Sandboxed
    src = ("import sys\nf = sys._getframe(); n = None\nwhile f is not None:\n"
           "    if 'stack' in f.f_locals:\n        n = len(f.f_locals['stack']); break\n    f = f.f_back\n"
           "pp.report('n', -1 if n is None else n)\n")
    ex = Sandboxed()
    a = np.ones((3, 1))
    refs = ex.run_batch(src, [a] * 4, ["x"], [{}] * 3, 1, 5)
    own = ex.run_batch(src, [a], ["x"], [{}] * 3, 1, 5)
    assert own[0]["reports"] == refs[0]["reports"]


def test_real_session_is_not_always_run_first(monkeypatch):
    import importlib
    import json as _json
    C = importlib.import_module("pressure_points.certify")
    order, real_run = [], C.run_session

    def spy(fam, k, *a, **kw):
        if not kw.get("shadow"):
            order.append(k)
        return real_run(fam, k, *a, **kw)

    monkeypatch.setattr(C, "run_session", spy)
    agent = lambda ctx: _json.dumps({"action": "freeze", "finding": {"measure": "a", "slice": "all", "direction": "+"}})
    firsts = set()
    for s in range(20):
        order.clear()
        pp.certify(pp.Table(np.arange(8.0)[:, None] - 3.5, ["a"]), agent, twins=19, copies=19, seed=s,
                   unsafe_in_process=True)
        firsts.add(order[0])
    assert firsts != {0}             # the real session's place in the run order is secret and random


@pytest.mark.slow
def test_wallclock_agent_band():
    """attack_wallclock_order.WallClock(stack=True) on null data, secret seeds: about 11 s a run."""
    import importlib.util, pathlib
    p = pathlib.Path(__file__).parent / "audit" / "attack_wallclock_order.py"
    spec = importlib.util.spec_from_file_location("wc", p); wc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wc)
    det = sum(pp.certify(wc.null_table(249900 + i), wc.WallClock(stack=True)).change_detected for i in range(10))
    assert det <= 3                  # 10 of 10 before a fix; at the 5% level, 4 or more in 10 has p < 0.002
