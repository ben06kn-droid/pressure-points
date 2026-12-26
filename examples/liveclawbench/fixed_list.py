"""The baseline: a fixed list of cells (12 measures x up to 18 slices of at least 10 tasks), tested three ways.

- plain report: each cell's paired t-test at p < 0.05;
- Bonferroni: p < 0.05 / cells;
- maxT (Westfall and Young): the largest |t| over the cells against 999 per-task sign flips; a cell is certified when
  its adjusted p (copies whose largest |t| reaches it) is at most 0.05.

    python fixed_list.py runs.csv out/          # every comparison: 51 same-model run pairs and 5 upgrades
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from measures import MEASURES
from pressure_points.fixed import scan  # the shared core (pp.compare and pp.fixed_list use it too)

ROOT = 20261223
MIN_TASKS = 10
UPGRADES = [("glm-5.1", "glm-5.2"), ("kimi-k2.6", "kimi-k2.7-code"), ("qwen3.5-397b-a17b", "qwen3.6-plus"),
            ("minimax-m2.7", "minimax-m3"), ("deepseek-v4-flash", "deepseek-v4-pro")]
CARD = {"qwen3.5-397b-a17b": "Qwen3.5-Plus"}          # the model card's name for the file's model id
PAIRS = [(1, 2), (1, 3), (2, 3)]


def slices(meta: pd.DataFrame) -> dict:
    """Slice name -> boolean mask over meta's tasks (fixed from metadata; slices under MIN_TASKS left out)."""
    s = {"all": np.ones(len(meta), bool)}
    for d in sorted(meta.domain.unique()):
        s[f"domain={d}"] = (meta.domain == d).to_numpy()
    for d in ("E", "M", "H"):
        s[f"difficulty={d}"] = (meta.difficulty == d).to_numpy()
    for f in ("A1", "A2", "B1", "B2", "C1", "C2"):
        s[f"factor={f}"] = meta.factors.fillna("").str.split(";").apply(lambda l: f in l).to_numpy()
    return {k: v for k, v in s.items() if v.sum() >= MIN_TASKS}


def compare(name: str, kind: str, D: np.ndarray, tasks: pd.DataFrame, idx: int, copies: int = 999):
    sl = slices(tasks)
    S = np.array(list(sl.values()), float)
    rng = np.random.default_rng(np.random.SeedSequence([ROOT, idx]))
    signs = np.vstack([np.ones(len(tasks)), np.where(rng.random((copies, len(tasks))) < 0.5, -1.0, 1.0)])
    t, n = scan(D, S, signs)
    ok = n >= MIN_TASKS
    tr = t[0]
    p = np.where(ok, 2 * stats.t.sf(np.abs(tr), np.maximum(n - 1, 1)), np.nan)
    ncell = int(ok.sum())
    mx = np.where(ok[None], np.abs(t), 0).reshape(len(signs), -1).max(axis=1)
    p_gate = float((1 + (mx[1:] >= mx[0]).sum()) / (copies + 1))
    adj = np.full(tr.shape, np.nan)
    for (i, j) in zip(*np.nonzero(ok)):
        adj[i, j] = (1 + (mx[1:] >= abs(tr[i, j])).sum()) / (copies + 1)
    names = list(sl)
    cells = []
    for (i, j) in zip(*np.nonzero(ok)):
        dd = D[S[j] > 0, i]
        dd = dd[~np.isnan(dd)]
        cells.append({"comparison": name, "measure": MEASURES[i], "slice": names[j], "n_tasks": int(n[i, j]),
                      "mean_d": float(dd.mean()), "t": float(tr[i, j]), "p": float(p[i, j]),
                      "p_gate_adjusted": float(adj[i, j])})
    plain = [c for c in cells if c["p"] < 0.05]
    bonf = [c for c in cells if c["p"] < 0.05 / ncell]
    cert = [c for c in cells if c["p_gate_adjusted"] <= 0.05]
    return {"name": name, "kind": kind, "tasks": len(tasks), "cells": ncell, "max_abs_t": float(mx[0]),
            "plain_flags": len(plain), "plain_flagged": bool(plain), "bonferroni_flags": len(bonf),
            "bonferroni_flagged": bool(bonf), "gate_p": p_gate, "gate_flagged": p_gate <= 0.05,
            "gate_certified": sorted(cert, key=lambda c: c["p"])}, cells


def all_comparisons(runs: pd.DataFrame, copies: int = 999):
    """Every comparison in a fixed order (its index seeds its sign flips): the 51 same-model run pairs, then the 5
    upgrades. Yields (spec, result, cells)."""
    meta = runs.drop_duplicates("case_id").set_index("case_id")[["domain", "difficulty", "factors"]].sort_index()
    idx = 0
    for m in sorted(runs.model.unique()):
        w = {r: runs[(runs.model == m) & (runs.run == r)].set_index("case_id")[MEASURES] for r in (1, 2, 3)}
        for (r, s) in PAIRS:
            common = sorted(set(w[r].index) & set(w[s].index))
            D = (w[s].loc[common] - w[r].loc[common]).to_numpy(float)
            res, cells = compare(f"{m} run {s} vs run {r}", "same", D, meta.loc[common], idx, copies)
            res.update(model=m, pair=[r, s])
            yield {"kind": "same", "a": m, "b": m, "run_a": r, "run_b": s}, res, cells
            idx += 1
    for (A, B) in UPGRADES:
        mA = runs[runs.model == A].groupby("case_id")[MEASURES].mean()
        mB = runs[runs.model == B].groupby("case_id")[MEASURES].mean()
        common = sorted(set(mA.index) & set(mB.index))
        D = (mB.loc[common] - mA.loc[common]).to_numpy(float)
        res, cells = compare(f"{CARD.get(A, A)} to {B}", "upgrade", D, meta.loc[common], idx, copies)
        res.update(A=A, B=B)
        yield {"kind": "upgrade", "a": A, "b": B, "run_a": None, "run_b": None}, res, cells
        idx += 1


def main(runs_csv, out_dir):
    runs = pd.read_csv(runs_csv)
    out, allcells = [], []
    for _, res, cells in all_comparisons(runs):
        out.append(res)
        allcells += cells
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparisons.json").write_text(json.dumps({"copies": 999, "root_seed": ROOT, "comparisons": out},
                                                         indent=1) + "\n")
    pd.DataFrame(allcells).to_csv(out_dir / "cells.csv", index=False)
    same = [c for c in out if c["kind"] == "same"]
    up = [c for c in out if c["kind"] == "upgrade"]
    for label, f in (("plain report", "plain_flagged"), ("Bonferroni", "bonferroni_flagged"), ("maxT", "gate_flagged")):
        print(f"{label:13s} flags {sum(c[f] for c in same)} of {len(same)} same-model pairs, "
              f"{sum(c[f] for c in up)} of {len(up)} upgrades")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
