"""Tests the first audit round's angle-3 auditor proposed (replay and run order), adapted to the fixes."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

import pressure_points as pp
import importlib

C = importlib.import_module("pressure_points.certify")   # pp.certify is the function
from pressure_points.scripted import Greedy

from conftest import null_table


# 1. A stateful agent can tell the real session: it is always processed first.
def test_the_real_session_is_not_always_processed_first(monkeypatch):
    order, real = [], C.run_session

    def spy(fam, k, store, fn, shadow=False):
        if not shadow:
            order.append(k)
        return real(fam, k, store, fn, shadow)
    monkeypatch.setattr(C, "run_session", spy)
    firsts = set()
    for _ in range(10):
        order.clear()
        pp.certify(null_table(0), Greedy(), twins=19, copies=9, unsafe_in_process=True)
        firsts.add(order[0])
    assert firsts != {0}          # with a secret uniform order, P(all 10 first = 0) = 20**-10


class _RememberingGreedy:
    def __init__(self):
        self.inner, self.frozen, self.version = Greedy(36), False, "test.RememberingGreedy"

    def reply(self, ctx):
        if self.frozen:
            return '{"action": "decline"}'
        r = self.inner.reply(ctx)
        self.frozen = '"freeze"' in r
        return r


@pytest.mark.slow
def test_an_agent_that_declines_after_its_first_freeze_keeps_the_level():
    # shipped: ~19% at copies=39 (P(real clears) ~ 1 - (39/40)**6 plus ~5%); fixed: ~5%.
    det = sum(pp.certify(null_table(k), _RememberingGreedy(), twins=19, copies=39, unsafe_in_process=True)
              .change_detected for k in range(100))
    assert det <= 11              # P(Bin(100, .05) >= 12) ~ 0.005


# 2. A rerun with the same log is not a replay when a program's output varies from run to run.
@pytest.mark.parametrize("src", [
    "import os\nprint(os.getcwd())\npp.report('x', float(pp.data()[:, 0].mean()))",
    "pp.report('x', float(np.random.default_rng().random()))",
])
def test_a_rerun_with_the_log_makes_no_calls_even_if_programs_vary(src, tmp_path):
    t = pp.Table(np.random.default_rng(1).standard_normal((30, 2)), ["a", "b"])

    def ag(ctx):
        return json.dumps({"action": "code", "source": src}) if ctx.count("\n") == 1 else '{"action": "decline"}'
    ag.version = "test.varying-program"
    log = tmp_path / "log.jsonl"
    pp.certify(t, ag, copies=19, twins=3, log=log)
    calls = []
    ag2 = lambda ctx: calls.append(1) or ag(ctx)
    ag2.version = ag.version
    # shipped: the agent was asked again on the same coins. Closed: the replay makes no calls, or stops with
    # ReplayDiverged before asking.
    try:
        pp.certify(t, ag2, copies=19, twins=3, log=log)
    except pp.ReplayDiverged:
        pass
    assert calls == []


# 3. A completed log truncated to its seed line replays the coins with fresh replies.
def test_a_completed_log_cut_back_to_its_seed_line_is_refused(tmp_path):
    log = tmp_path / "log.jsonl"
    pp.certify(null_table(0), Greedy(), copies=9, unsafe_in_process=True, log=log)
    log.write_bytes(log.read_bytes().split(b"\n", 1)[0] + b"\n")
    with pytest.raises(pp.ReplayDiverged, match="has no last line"):
        pp.certify(null_table(0), Greedy(), copies=9, unsafe_in_process=True, log=log)
