"""One LiveClawBench comparison as a `pressure_points.Table`: rows are the 134 tasks, columns the 12 measures' per-task
differences (B minus A), NaN where a run is missing.

- An upgrade (model A to model B): each model's mean over its runs of the task (3 runs, fewer where a run was dropped).
- A same-model pair: run b minus run a of one model. Two runs of one model are the same system, so this is a null
  comparison: nothing changed.
"""
import numpy as np
import pandas as pd

import pressure_points as pp
from measures import MEASURES

DESCRIPTION = (
    "LiveClawBench: 134 tasks for an AI agent working in a sandboxed computer (email, calendar, coding, research, ...). "
    "Each row is one task; each column is one measure's difference between two versions of the agent on that task "
    "(B minus A). Measures: score (task success, 0 to 1); steps (agent turns); tool_calls; distinct_tools; "
    "max_repeat_streak (longest run of identical consecutive calls); write_then_check (share of write/edit calls "
    "followed by a read or exec); retries_after_error (calls repeating the previous, failed call's tool); error_results "
    "(calls whose result was an error); ended_clean (1 if the run ended with a final answer); output_chars (characters "
    "of the agent's messages); wall_seconds; browser_share (share of calls to the browser). Row metadata: domain, "
    "difficulty (E, M, H) and complexity factors (A1, A2, B1, B2, C1, C2).")


def load_runs(csv) -> pd.DataFrame:
    return pd.read_csv(csv)


def tasks(runs: pd.DataFrame) -> pd.DataFrame:
    return runs.drop_duplicates("case_id").set_index("case_id")[["domain", "difficulty", "factors"]].sort_index()


def differences(runs: pd.DataFrame, a: str, b: str, run_a: int | None = None, run_b: int | None = None) -> np.ndarray:
    """134 x 12, B minus A. With run_a and run_b: one model's run b minus its run a (a = b names the model)."""
    ids = tasks(runs).index
    if run_a is not None:
        w = {k: runs[(runs.model == m) & (runs.run == k)].set_index("case_id")[MEASURES] for m, k in ((a, run_a), (b, run_b))}
        A, B = w[run_a].reindex(ids), w[run_b].reindex(ids)
    else:
        A = runs[runs.model == a].groupby("case_id")[MEASURES].mean().reindex(ids)
        B = runs[runs.model == b].groupby("case_id")[MEASURES].mean().reindex(ids)
    return (B - A).to_numpy(float)


def rows(runs: pd.DataFrame) -> list:
    t = tasks(runs)
    return [{"domain": x.domain, "difficulty": x.difficulty,
             "factor": [f for f in (x.factors.split(";") if isinstance(x.factors, str) and x.factors else [])]}
            for _, x in t.iterrows()]


def comparison(runs: pd.DataFrame, a: str, b: str, run_a: int | None = None, run_b: int | None = None) -> pp.Table:
    """The agent is not told which models or runs are compared: it would know a same-model pair is a null comparison,
    and a model's name can carry beliefs about it. The text is the same for every session either way."""
    return pp.Table(differences(runs, a, b, run_a, run_b), MEASURES, rows(runs), DESCRIPTION)
