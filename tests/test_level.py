"""The false-positive check (C1, C3) and a planted change (C2): rules fixed before the first run
(release plan, checks C1-C3). Detected means p <= 0.05 and the real score is above zero."""
import time

import pytest

import pressure_points as pp
from pressure_points.scripted import Greedy

from conftest import null_table


def detections(n, copies, shift=0.0):
    hits = []
    for k in range(n):
        r = pp.certify(null_table(k, shift=shift), Greedy(max_reports=36), twins=19, copies=copies,
                       budget_bits=0.25, seed=k, unsafe_in_process=True)
        hits.append(r.change_detected)
    return sum(hits)


def test_c1_false_positives_in_under_a_minute(capsys):
    t0 = time.time()
    hits = detections(100, copies=39)
    secs = time.time() - t0
    with capsys.disabled():
        print(f"\nC1: {hits} of 100 null tables detected (rule: <= 13), {secs:.1f} s (rule: < 60 s)")
    assert hits <= 13 and secs < 60


def test_c2_a_planted_change_is_detected(capsys):
    hits = detections(100, copies=39, shift=0.8)
    with capsys.disabled():
        print(f"\nC2: {hits} of 100 tables with a 0.8 sd shift detected (rule: >= 90)")
    assert hits >= 90


@pytest.mark.slow
def test_c3_full_size_false_positives(capsys):
    t0 = time.time()
    hits = detections(200, copies=199)
    with capsys.disabled():
        print(f"\nC3: {hits} of 200 null tables detected at J = 199, 34 looks (rule: <= 21), {time.time() - t0:.0f} s")
    assert hits <= 21
