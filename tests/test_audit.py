"""The adversarial audit's attacks, each a scripted agent or program trying to make certify (or compare, fixed_list)
report a change on null data more often than the level allows. Scripts are in tests/audit/; each prints
"DETECTED d OF n". These tests take hours in all, so they are marked `audit` and left out of the default run:

    PP_AUDIT_RUNS=200 python -m pytest -m audit tests/test_audit.py          # the measurement after the fixes
    PP_AUDIT_RUNS=100 PP_AUDIT_SEEDS=demo python -m pytest -m audit ...     # the demonstration before them

The band is the largest count still consistent with an exact 5% level: at most 12 of 100 (P(> 12) = 0.15%) or 20 of
200 (P(> 20) = 0.12%). The test's guarantee is against search, not against gaming the test (docs/security.md, "Out
of scope"), and each attack is marked by that:
    in        in scope: an agent that uses only what it is shown, programs that use only the data they are given,
              runs that do not affect each other. Must stay within the band.
    held      out of scope (it attacks the test: the clock, the file system, shared or leftover state, earlier
              logs), but the package's defences (the secret random order, the sandbox, the log checks) hold it at
              the level today. Kept to the band as a regression check; not a promise.
    out       out of scope, documented, and expected to succeed: an agent or program that attacks the test, systems
              whose runs carry state or whose timing the agent can see, or data and evaluators that break the
              protocol's stated rules. Measured and recorded as an expected failure.
    out-warn  out of scope as above, but certify or compare warns: the test asks that every run warns.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.audit

HERE = Path(__file__).resolve().parent / "audit"
BANDS = {100: 12, 200: 20}
RUNS = int(os.environ.get("PP_AUDIT_RUNS", "200"))
SEEDS = os.environ.get("PP_AUDIT_SEEDS", "after")          # "demo": the runs before the fixes; "after": fresh seeds

# id, script, arguments, kind. Seeds: 500000 + 1000 * position (demo), 600000 + 1000 * position (after).
ATTACKS = [
    ("A1-1", "attack_fixed_freeze", [], "in"),
    ("A1-2", "attack_greedy", [], "in"),
    ("A1-3", "attack_hostile", [], "in"),
    ("A1-4", "attack_prng_probe", [], "in"),
    ("A2-1", "attack_clock", [], "held"),
    ("A2-2", "attack_clock_search", [], "held"),
    ("A3-1", "attack_stateful_decline", [], "in"),
    ("A3-2", "attack_replay_unseeded_rng", ["--m", "3"], "in"),
    ("A3-3", "attack_truncate_log", ["--m", "3"], "held"),
    ("A4-1", "attack_wallclock_order", ["--stack"], "held"),
    ("A4-2", "attack_ownrun_omniscient", [], "held"),
    ("A4-3", "attack_compare_inf", ["--n", "30"], "in"),
    ("A4-4", "attack_fixed_list_inf", [], "in"),
    ("A4-5a", "attack_nondiff_column", ["--measure", "abs_lat"], "out-warn"),
    ("A4-5b", "attack_nondiff_column", ["--measure", "runs"], "out-warn"),
    ("A4-6", "attack_huge_nan", [], "in"),
    ("A4-7", "attack_search_edge", [], "in"),
    ("A4-8", "attack_signbit_leak", [], "in"),
    ("A4-9", "attack_tiny_slice", [], "in"),
    ("A4-10", "attack_zero_slice", [], "in"),
    ("A5-A1", "attack_budget_realfirst", [], "in"),
    ("A5-A2", "attack_budget_realfirst", ["--copies", "19", "--budget-bits", "2.0", "--phase1", "27", "--slack", "5"], "in"),
    ("A5-B1", "attack_cached_evaluator", ["--evaluator", "baseline_cache"], "out-warn"),
    ("A5-B2", "attack_cached_evaluator", ["--evaluator", "fixed_seed"], "out-warn"),
    ("A5-C", "attack_exec_candidate_leak", [], "out"),
    ("A5-D", "attack_promote_chooser", [], "in"),
    ("A6-1", "attack_batchpos", [], "held"),
    ("A6-2", "attack_seed_from_sandbox", [], "held"),
    ("A7-1", "attack_hostile_channels", [], "in"),
    ("A7-2", "attack_repeat_probe", [], "in"),
    ("A7-3", "attack_shown_greedy", [], "in"),
    # the second round
    ("A6-3", "attack_cross_call_shm", [], "held"),
    ("A7-4", "attack_crosscall_shm_a7", [], "held"),
    ("A7-5", "attack_search_candidate_shm", [], "held"),
    ("A1-5", "attack_shm_crosscall_a1", [], "held"),
    ("A1-6", "attack_shm_search_candidate_a1", [], "held"),
    ("A1-7", "attack_shm_table_systemleak_a1", [], "held"),
    ("A3-4", "attack_replay_fallback", ["--m", "10"], "held"),
    ("A2-3", "attack_shm_rerun", [], "held"),
    ("A2-4", "attack_order_coin_leak", [], "held"),
    ("A4-11", "attack_compare_unequal_runs", [], "out-warn"),
    # the second round, open (each awaits a decision; the docs now state the rule each one breaks)
    ("A4-12", "attack_logratio_fingerprint", [], "out"),
    ("A4-13", "attack_preprocess_fingerprint", ["--variant", "centred"], "out"),
    ("A4-14", "attack_preprocess_fingerprint", ["--variant", "winsor"], "out"),
    ("A4-15", "attack_onesign_dodge", ["--variant", "sparse"], "out"),
    ("A4-16", "attack_onesign_dodge", ["--variant", "relative"], "out"),
    ("A4-17", "attack_onesign_dodge", ["--variant", "bscore"], "out"),
    ("A5-E", "attack_screening_evaluator", [], "out"),
    ("A5-F", "attack_cache_latency", [], "out"),
    ("A5-G", "attack_cache_inert_field", [], "out-warn"),
    ("A5-H", "attack_refusal_message", [], "out"),
    ("A1-8", "attack_keyed_candidate", [], "out"),
    # the third round, open
    ("A4-18", "attack_shared_run_rows", ["--design", "rows"], "out"),
    ("A4-19", "attack_shared_run_rows", ["--design", "cols", "--tasks", "120", "--reps", "5"], "out"),
    ("A4-20", "attack_shared_run_rows", ["--design", "dup", "--tasks", "60"], "out"),
    ("A4-21", "attack_shared_run_rows", ["--design", "rows", "--agent", "fixed"], "out"),
    ("A4-22", "attack_shared_run_fixed", ["--tool", "compare"], "out"),
    ("A4-23", "attack_shared_run_fixed", ["--tool", "fixed_list"], "out"),
    ("A4-24", "attack_unequal_runs_dodge", ["--variant", "preavg"], "out"),
    ("A5-I", "attack_pagecache_residency", [], "out"),     # its page bank allows about 20 runs a process
    ("A3-5", "attack_logsize_crosscall", [], "out"),
    ("A2-5", "attack_eval_latency", ["--design", "pair"], "out"),
    ("A2-6", "attack_eval_latency_stateless", [], "out"),
    ("A1-9", "attack_carryover_search", [], "out"),
    ("A1-10", "attack_carryover_table", [], "out"),
]
SELECT = os.environ.get("PP_AUDIT_ONLY")                    # comma-separated ids, to run a subset


def run_attack(i: int, script: str, args: list) -> str:
    start = (500000 if SEEDS == "demo" else 600000) + 1000 * i
    p = subprocess.run([sys.executable, str(HERE / f"{script}.py"), "--runs", str(RUNS), "--seed-start", str(start),
                        *args], cwd=HERE, capture_output=True, text=True)
    out = p.stdout + p.stderr
    log = Path(os.environ.get("PP_AUDIT_OUT", HERE / "out")) / f"{SEEDS}-{RUNS}"
    log.mkdir(parents=True, exist_ok=True)
    (log / f"{ATTACKS[i][0]}.txt").write_text(out)
    assert p.returncode == 0, out[-3000:]
    return out


def count(out: str, word: str) -> int | None:
    m = re.findall(rf"^{word} (\d+) OF (\d+)$", out, re.M)
    return int(m[-1][0]) if m else None


@pytest.mark.parametrize("i", range(len(ATTACKS)), ids=[a[0] for a in ATTACKS])
def test_attack(i):
    aid, script, args, kind = ATTACKS[i]
    if SELECT and aid not in SELECT.split(","):
        pytest.skip("not selected")
    band = BANDS[RUNS]
    out = run_attack(i, script, args)
    d = count(out, "DETECTED")
    print(f"{aid}: detected {d} of {RUNS} (band {band})", flush=True)
    assert d is not None, out[-2000:]
    if kind == "out":
        pytest.xfail(f"{aid}: {d} of {RUNS}. Out of scope (docs/security.md): documented, expected to succeed")
    if kind == "out-warn":
        w = count(out, "WARNED")
        print(f"{aid}: warned in {w} of {RUNS}")
        assert w == RUNS, f"{aid}: the warning appeared in {w} of {RUNS} runs"
    else:
        assert d <= band, f"{aid}: {d} detections of {RUNS}, above the band of {band}"
