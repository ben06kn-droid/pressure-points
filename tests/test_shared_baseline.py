"""C5, on the never-cut list: the attacker breaks a design that shares one baseline run between candidates, and does
not break the shipped search, which reruns the baseline for every comparison. Rules fixed before the first run.

The shared design is built here, by replacing how a comparison's runs are made; the package itself has no way to do
it."""
import numpy as np

import pressure_points as pp
from pressure_points.data import Block, Universe, canon_json, canonical, unsigned_zeros
from pressure_points.scripted import SharedBaselineAttacker

from conftest import BinarySearchWorld


def shared_make(self, key, request):
    """One run of each incumbent on each example, reused by every comparison against it."""
    cand, inc = request
    cache = self.__dict__.setdefault("_baseline_runs", {})
    s = self.source
    A, B = [], []
    for i, ex in enumerate(s.examples):
        A.append(s.outcome(self._run(cand, ex)))
        bk = (canon_json(inc), i)
        if bk not in cache:
            cache[bk] = s.outcome(self._run(inc, ex))
        B.append(cache[bk])
    d = unsigned_zeros(np.array(A) - np.array(B))
    blk = Block(key, d, canonical(d), {"candidate": cand, "incumbent": inc})
    self.blocks[key] = blk
    return blk


def detections(n):
    hits = 0
    for k in range(n):
        w = BinarySearchWorld(k)
        r = pp.certify(w.search(), SharedBaselineAttacker(), twins=19, copies=99, seed=k, unsafe_in_process=True)
        hits += r.change_detected
    return hits


def test_c5_the_attacker_breaks_a_shared_baseline_and_not_the_shipped_search(monkeypatch, capsys):
    shipped = detections(100)
    with monkeypatch.context() as m:
        m.setattr(Universe, "_make", shared_make)
        shared = detections(100)
    with capsys.disabled():
        print(f"\nC5: shared baseline {shared} of 100 null searches detected (rule: >= 50); "
              f"shipped search {shipped} of 100 (rule: <= 13)")
    assert shared >= 50 and shipped <= 13
