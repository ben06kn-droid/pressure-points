"""Invariants the first audit round said the level depends on (angles 1, 6 and 7), pinned as fast tests."""
import json

import numpy as np

import pressure_points as pp
from pressure_points.config import Config
from pressure_points.sandbox import InProcess
from pressure_points.session import Family
from pressure_points.view import Meter, display

from conftest import null_table


def test_a_copy_differs_from_the_real_data_only_by_row_signs_with_no_negative_zero_or_nan_payload():
    v = np.random.default_rng(0).standard_normal((40, 3))
    v[::7, 1] = 0.0
    v[3, 2] = np.nan
    fam = Family(pp.Table(v, ["a", "b", "c"]), Config(seed=11), InProcess())
    real = fam.block_values(0, "table")
    for k in range(1, 6):
        twin = fam.block_values(k, "table")
        assert np.array_equal(np.abs(twin), np.abs(real), equal_nan=True)
        z = twin == 0
        assert not np.signbit(twin[z]).any()
        assert twin[np.isnan(twin)].tobytes() == real[np.isnan(real)].tobytes()


def test_pp_seed_and_numpy_s_draws_are_the_same_in_every_copy_so_no_session_strays():
    src = "pp.report('seed', pp.seed)\npp.report('draw', float(np.random.random()))\nimport random\n" \
          "pp.report('hash', hash('abc') % 1000)\n"

    class Probe:
        version = "test.Probe"

        def reply(self, context):
            if context.count("\n") == 1:
                return json.dumps({"action": "code", "source": src})
            return '{"action": "decline"}'

    for executor in ({"unsafe_in_process": True}, {}):
        r = pp.certify(null_table(1), Probe(), twins=9, copies=19, seed=3, **executor)
        assert all(s["on_shared_path"] and s["clears"] == 0 for s in r.record["sessions"])


def test_a_number_equal_to_the_largest_reference_does_not_clear():
    cfg = Config(seed=0)                           # 34 looks; four references are enough for the rule
    refs = [{"outcome": "ok", "stdout": "", "stderr": "", "reports": [["x", float(v)]]} for v in (1, 2, 3, 5)]
    own = {"outcome": "ok", "stdout": "", "stderr": "", "reports": [["x", 5.0]]}
    m = Meter()
    assert display(own, refs, m, cfg)["reports"] == [["x", "2.5"]] and m.clears == 0 and m.used == 1
    own["reports"] = [["x", 5.0000001]]
    assert display(own, refs, m, cfg)["reports"] == [["x", "5"]] and m.clears == 1


def test_a_session_s_own_run_is_always_a_batch_of_one():
    sizes = []

    class Counting(InProcess):
        def run_batch(self, source, arrays, *a, **kw):
            sizes.append(len(arrays))
            return super().run_batch(source, arrays, *a, **kw)

    from pressure_points.scripted import Greedy
    from pressure_points.store import ReplyStore
    from pressure_points.agent import model_fn
    from pressure_points.session import run_session
    fam = Family(null_table(2), Config(seed=4, copies=19, twins=5), Counting())
    st = ReplyStore("v")
    run_session(fam, 0, st, model_fn(Greedy()), shadow=True)
    n_ref = len(sizes)
    assert n_ref >= 1 and all(s == 19 for s in sizes)
    for k in range(6):
        run_session(fam, k, st, model_fn(Greedy()))
    assert all(s == 1 for s in sizes[n_ref:]) and len(sizes) > n_ref
