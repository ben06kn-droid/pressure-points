# The LiveClawBench example: data and measures

The file is `data/v0.2.1-00000-of-00001.parquet` of
[Mosi-AI/LiveClawbench-trajectories](https://huggingface.co/datasets/Mosi-AI/LiveClawbench-trajectories) at revision
`c3cfa229a90a8d540c88b9c490ac3dd88db1425a` (MIT licence). `data_check.py` checks its SHA-256 and counts.

## What the file holds
- 6,834 rows: 17 models × 134 tasks × 3 runs. Columns include model_name, case_id, domain, difficulty,
  complexity_factor (a list), score (0 to 1) and the trajectory (ATIF-v1.2 JSON).
- **The run** is the sample_id suffix (`<model>_<case>_<run>`); there is no run column.
- **Model names are lowercase.** The model card's Qwen3.5-Plus is `qwen3.5-397b-a17b`: it is the only model in the
  file without a name on the card, and its overall average (57.0) equals the card's Qwen3.5-Plus and no other's.
- **Difficulty** in the file: E 56, M 58, H 20 tasks.
- **82 runs have an empty trajectory** and no score. They are dropped. 5 more runs have a trajectory but no score:
  their score is missing and their other measures are kept.
- Token counts are zero in 966 runs, so output length is counted in characters.

## Measures (12), per run
- **Calls and results:** calls are the `tool_calls` of agent steps, in step order and then list order. Each call's
  result is the observation result with the matching `source_call_id`.
- **An error result** is content whose first 600 characters do any of these: begin with a JSON object whose first key
  is `"status": "error"`, `"error"`, or `"success": false`; contain `Command exited with code`; begin with
  `Validation failed for tool`; contain `Traceback (most recent call last)`.

| # | Measure | Definition |
|---|---|---|
| 1 | score | the file's score (0 to 1) |
| 2 | steps | agent steps |
| 3 | tool_calls | calls |
| 4 | distinct_tools | distinct function names |
| 5 | max_repeat_streak | longest run of consecutive identical calls (same function, same arguments as sorted JSON); 0 with no calls |
| 6 | write_then_check | share of `write`/`edit` calls whose next call is `read` or `exec`; missing with no writes |
| 7 | retries_after_error | calls whose previous call returned an error and that use the same function |
| 8 | error_results | calls whose result is an error |
| 9 | ended_clean | 1 if the last step is an agent step with no calls (a final answer), else 0 |
| 10 | output_chars | characters of agent step messages |
| 11 | wall_seconds | last step's timestamp minus the first's |
| 12 | browser_share | share of calls to `browser`; missing with no calls |

## Comparisons
- **Same model, two runs** (17 models × run pairs 1-2, 1-3, 2-3 = 51): run b minus run a, task by task. Nothing
  changed between them, so these are null comparisons. A task is left out if either run was dropped.
- **Upgrades** (5): GLM-5.1 to GLM-5.2, Kimi-K2.6 to Kimi-K2.7-Code, Qwen3.5-Plus to Qwen3.6-Plus, MiniMax-M2.7 to
  MiniMax-M3, DeepSeek-V4-Flash to DeepSeek-V4-Pro. Each model's value on a task is the mean of its usable runs.

## The fixed list (`fixed_list.py`)
- **Slices (18):** all tasks; 10 domains; difficulty E, M, H; complexity factors A1, A2, B1, B2 (C1 and C2 have fewer
  than 10 tasks and are left out). With 12 measures that is up to 216 cells.
- A cell with fewer than 10 usable tasks is left out; a task missing one measure is left out of that measure's cells.
- **The paired t** uses ddof 1 and a two-sided p from t with n − 1 degrees of freedom. Every difference 0: t = 0. Zero
  spread with a nonzero mean: t = ±∞.
- **Plain report:** any cell at p < 0.05. **Bonferroni:** p < 0.05 / cells tested. **maxT:** the largest |t| over the
  cells against 999 per-task sign flips (seeded by the comparison's index); a cell is certified at adjusted p ≤ 0.05.

## In `certify`
`table.py` gives one comparison as a `pressure_points.Table`: one row per task (134), the 12 measures' differences as
columns, and each task's domain, difficulty and complexity factors as row metadata the agent can slice on.
