# Pressure Points

Search hard enough and something will look convincing.

Tests whether an AI agent that hill-climbed a system, explored a comparison or ran an autoresearch loop found a real difference, with a false-positive rate of at most 5%, for a fraction of the model calls that rerunning the agent would take.

**Which one do you need?**

| Your situation | Use |
|---|---|
| Two versions and one score, the question fixed before you looked | `pp.compare(a, b)` |
| Unsure whether your eval is big enough | `pp.plan(n_tasks, sd=...)` or `pp.plan(n_tasks, disagreement=...)` |
| Several variants or cells fixed in advance | `pp.fixed_list(diffs)` (maxT) |
| An agent explored freely, or hill-climbed | `pp.certify(table_or_search, agent)` |
| One finding to check | `pp.compare` on fresh runs |

Short answers to common questions: [docs/faq.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/faq.md).

The first three, and checking a finding: [docs/functions.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/functions.md).
When the things to test can be listed in advance, use `pp.fixed_list`: in the package's own comparison with a
scripted analyst, a change on a tenth of the tasks was detected at 1 sd in 95 of 100 tables by a fixed list over
every measure in every group, and in 6 of 100 by `certify` ([docs/results.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/results.md)).

**What `certify` tests, and what it does not:**
- **It tests whether *anything* differs** between the two versions (or between some proposed system and the
  baseline), at an exact 5% level, for any search by an agent that uses only what it is shown: whatever it tries
  and however much, including trying many things and keeping the best (p-hacking). The seed is secret by default.
- **It does not cover gaming the test:** an agent or program that attacks it (clocks and timing, shared or leftover
  state, the file system, earlier logs), or systems whose runs carry state from one to the next or whose timing the
  agent can see. The sandbox reduces these; it does not remove them ([docs/security.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/security.md#out-of-scope)).
- **It does not certify *which* finding.** The agent's finding is a description. A real change in one place can let
  an agent recover the labels from unlabelled data and pin a false finding somewhere else, and the test cannot tell
  (in one check, in the research harness, a scripted analyst did this in 187 of 200 datasets; see
  [docs/theory.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/theory.md), section 4).
- **For a specific finding,** test a list fixed in advance, or confirm the agent's finding with one new run.
- **When a holdout is simpler:** if data are cheap, let the agent explore half the tasks and test its finding on the
  other half. Use `certify` when the agent must see all of the data.

**Three numbers.**
- **51 of 51:** an ordinary report (a paired t-test per cell at p < 0.05) flags a change in 51 of 51 comparisons of
  two runs of the same model on LiveClawBench, where nothing changed. A Bonferroni correction over the same cells
  flags 0 of 51 and still catches all 5 upgrades: the point is the uncorrected report, not that a correction is hard.
- **508 of 10,000:** false positives of `certify` with a scripted analyst over fresh null tables, against 500 at an
  exact 5% level ([docs/results.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/results.md)).
- **94 against 5:** of 100 null searches, an analyst built to exploit a shared baseline run detects a "change" in 94;
  against the shipped search, which reruns the baseline for every comparison, in 5.

**What is new.** The guarantee is a randomization test and is not new. What is new is making it cheap for agents:
the reruns on relabelled data share the agent's replies wherever they see the same thing, so they cost a fraction of
running the agent again ([What it costs](#what-it-costs)).

## Install and quickstart (no model calls)

```
pip install pressure-points             # numpy and scipy; "pressure-points[anthropic]" adds the Claude client
```

To run the examples and the checks, clone the repository:

```
git clone https://github.com/ben06kn-droid/pressure-points.git && cd pressure-points
python3 -m venv .venv && source .venv/bin/activate
pip install ".[example,test]"           # adds pandas and pyarrow for the examples, pytest for the checks
python examples/quickstart.py           # about 30 seconds: 100 null comparisons and 10 changed ones
python examples/quickstart_search.py    # a few seconds: the same for a scripted hill-climber
python scripts/checks.py                # the checks, and the docs' figures against them (about 6 minutes)
```

Linux and macOS, Python 3.11 or later; on Windows, use WSL. The agent's programs run in the operating system's
sandbox; it passes on macOS, Ubuntu 22.04, and Ubuntu 24.04 once user namespaces are allowed, and inside a container
you pass `unsafe_in_process=True`. Details and the three ways forward when there is no sandbox:
[docs/security.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/security.md). How to read what the quickstarts print: [docs/results-guide.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/results-guide.md).

## Plug in your agent

An agent is an object with `reply(context: str) -> str`, or a plain function of that shape. The context is the
whole session so far, as lines of JSON; the reply is one JSON action (run a program, freeze a finding, or decline).

```python
import pressure_points as pp

class MyAgent(pp.Agent):
    version = "my-model-v3 prompt-7 temp-1"     # stored replies are reused only under the same version

    def reply(self, context: str) -> str:
        return my_model(system=pp.SYSTEM_PROMPT, user=context)

table = pp.Table(values, columns=["accuracy", "latency"], rows=[{"suite": "math"}, ...],
                 description="the same agent before and after a prompt change, on 120 tasks")
result = pp.certify(table, MyAgent(), log="replies.jsonl")
print(result.summary())
```

- `values[i, j]` is measure j's difference (B minus A) on task i; `rows` holds each task's metadata, fixed before the
  comparison. The agent sees the data only through programs whose numbers are shown when they beat relabelled copies.
- **One call per question.** Pass `log=`: a rerun of a table with the same log replays the same secret seed and
  replies and makes no calls; if a program gives different numbers this time, it stops with `pp.ReplayDiverged`
  rather than give a new result on the same coins. The log records the question (the settings, the agent's version and a hash of the
  data) and refuses a rerun that asks another one. Every call without the log is a new test; rerunning until
  p ≤ 0.05 breaks the 5% level. A search is never replayed, so a search's used log is refused (below).
- The agent may keep memory within a call, but not across calls on the same data, and nothing it is given may say
  which version is which.
- `pp.SYSTEM_PROMPT` is the protocol as the agent reads it. The package ships a Claude client
  (`pressure_points.models.anthropic`, off unless `allow_calls=True`; set `ANTHROPIC_API_KEY`) and scripted analysts
  (`pressure_points.scripted`) for trying your setup without a model.
- Everything else (the context's format, every action and option, the rules, the client):
  [docs/protocol.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/protocol.md).

## Plug in your evaluator: hill-climbing and autoresearch

If your agent proposes systems (prompts, configurations, programs) and you score them on examples, use `Search`.
You supply `run(system, example) -> outcome`; the package runs every comparison as a fresh pair of runs.

```python
def run(system, example):
    """Run `system` once on `example`, fresh, and return its score (a number, or a dict of numbers)."""
    return float(my_pipeline(**system).solve(example) == example.answer)

search = pp.Search(run, examples, baseline={"prompt": "v1"}, rows=[{"source": e.source} for e in examples],
                   description="prompt variants for a maths tutor, scored pass/fail")
result = pp.certify(search, MyAgent(), log="replies.jsonl")
```

- The agent adds two actions: evaluate a candidate (any JSON your `run` accepts) and promote one to incumbent.
- `run` must make a fresh, random run each time, and its outcome must not depend on which system is the incumbent.
  If a candidate is code, run it in a separate, sandboxed process: code that runs inside the certify process can read
  the seed ([docs/security.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/security.md)).
- The baseline is rerun for every comparison: a shared baseline run would let an agent read the labels (the third
  number above).
- A detection says some proposed system differs from the baseline, not which one. A search is not replayed from a
  log: your system's runs are made fresh.
- Details: [docs/protocol.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/protocol.md#plug-in-your-evaluator-hill-climbing-and-autoresearch).

**Before you use search mode:**
- **A row must be an independent run of your whole pipeline.** If one trained model is scored on many examples, the
  rows share its training noise and identical recipes can look different (in a reviewer's simulation, 46 of 100 null
  searches, against 7 of 100 with one training run per row). For trained models, rows are training runs, not test
  examples.
- **Deterministic evaluation is not supported yet.**
- **One agent per call.** Several agents calling it separately need a correction across calls.
- **A detection means a difference from the baseline on these rows.** It does not say the candidate is better, by
  how much, or that it holds beyond this data.

## What it costs

A check by full reruns costs K extra sessions, one per twin (K = 19 by default). Here a twin that sees the same text
as the real session reuses its replies, so the cost, as a share of a full rerun, is roughly

    share ≈ 1/(K + 1) + (sessions that stray)/(K + 1) × (fraction of a session each still has to run)

In absolute terms a check makes the share × (K + 1) sessions' worth of agent calls, one of which is the real session
you run anyway. At the defaults (K = 19) that is 1.4 extra sessions for the scripted analyst on synthetic null tables
(12.2%) and 0.6 for the scripted hill-climber in a null search (8.0%), against 19 for a full rerun. With Claude Opus
5.5 on LiveClawBench at K = 39 it was 2.3 extra sessions on same-model comparisons (8.2%) and 3.3 on upgrades
(10.7%), against 39. More twins allow a smaller p and cost a smaller share, but more sessions (the scripted table
analyst, J = 199, measured below):

| Twins (K) | Smallest possible p | Agent calls, share of a full rerun | Extra sessions' worth | A full rerun |
|---|---|---|---|---|
| 19 | 0.05 | 12.2% | 1.4 | 19 |
| 39 | 0.025 | 9.0% | 2.6 | 39 |
| 99 | 0.01 | 8.4% | 7.4 | 99 |

![The real session and its twins share one path of replies; one twin's number clears by luck and it strays onto replies of its own](https://raw.githubusercontent.com/ben06kn-droid/pressure-points/main/docs/img/shared-path.svg)

A twin strays when one of its numbers clears its bar by luck; the look budget caps that at about 17% a twin at the
defaults, for programs that do not tell their own run from a reference copy. A program that can (by the clock, for
example) attacks the test and is out of scope: it can make every session stray, and a call can then cost a full
rerun. Measured, with cooperative scripted agents:

| Mode and agent | Twins (K) | Session length | Twins that strayed | Agent calls | Runs of your systems |
|---|---|---|---|---|---|
| Tables, scripted analyst, synthetic nulls (J = 199) | 9 / 19 / 39 / 99 | 2 | 13% to 15% | 17.3% / 12.2% / 9.0% / 8.4% | |
| Search, scripted hill-climber, nothing better (J = 99) | 9 / 19 / 39 | 9 | 5% to 6% | 13.3% / 8.0% / 5.9% | 12.5% / 7.0% / 4.7% |
| Search, scripted hill-climber, one candidate better (J = 99) | 9 / 19 / 39 | 9 | 6% to 7% | 20.1% / 12.1% / 7.6% | 17.6% / 10.1% / 5.7% |
| Claude Opus 5.5 on LiveClawBench, same model, 34 comparisons (J = 199) | 39 | 4.7 | 8% | 8.2% | |
| Claude Opus 5.5 on LiveClawBench, upgrades, 15 sessions (J = 199) | 39 | 4.5 | 9% | 10.7% | |

The Claude rows are a registered run of 49 comparisons, with pass rules set in advance, through a model client that
does not ship. Every result, the checks behind them and the LiveClawBench worked example:
[docs/results.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/results.md). Why the test is exact:
[docs/theory.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/theory.md).

## Limits

- Paired comparisons of two versions only (in search mode, each comparison is such a pair).
- The test is of a sharp null: the two versions are the same system. A change in spread or in correlations is a
  change.
- The agent's finding is not certified (above, and [docs/theory.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/theory.md)).
- The level holds only while the agent cannot know the coins: keep the reply log and `result.record`, which hold the
  seed, where the agent cannot read them, and pass a seed yourself only to an agent that cannot see it.
- The guarantee is against search, not against gaming the test. What is out of scope, with the rates the audits
  measured: [docs/security.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/security.md#out-of-scope).
- One agent per call. Several agents calling it separately need a correction across calls.
- The synthetic results come from scripted analysts, not from a model.

## Planned

- **Backtests and trading signals.** Table mode covers daily P&L only for signals built from one day's returns;
  for signals that use several days, estimated betas or trading costs, a table of precomputed P&L is not covered.
  A search in which the agent writes signal programs and the package flips the returns and recomputes every P&L,
  and a validity test of the sign flip on real returns, are planned:
  [docs/finance.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/finance.md).
- **Defences against gaming the test.** Tripwires that void a call when the agent's programs try to game the test
  (clocks, the file system, leftover state) after the prompt has told them not to, with the count of voided calls
  reported; and, as an alternative, a deterministic environment for programs, with no clock or shared state.

## Background

Pressure Points began as a test for trading strategies found by AI agents. A long enough search over market data
always turns up strategies that backtest well, and the usual corrections assume a fixed list of tries, which an
agent's search is not. An earlier iteration of this project, *The Observable Garden* (October 2026,
[SSRN 7616559](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7616559)), proposed rerunning the whole search on
data with nothing in it. Rerunning an agent a hundred times costs too much, and that led to the method here: show the
agent a number as it is only when it beats every null copy, so the reruns can share its replies. It was first tested
with Claude Opus 5.5 writing its own signal code on synthetic market panels
([docs/finance.md](https://github.com/ben06kn-droid/pressure-points/blob/main/docs/finance.md)). The same test applies
whenever an agent compares two versions of a system, which is what this release covers. Tables of daily P&L from
one-day signals work today; the mode in which the agent writes its own signal code returns in a later version
([Planned](#planned)).

## Prior work

- **The Observable Garden** (Ben Knaster; SSRN 7616559, October 2026,
  https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7616559) is the source of the rerun principle for adaptive
  searches that this package uses.
- **Inference after coding agents** (Gunsilius, Van Dijcke and Wüthrich; arXiv 2611.23174) finds frontier coding
  agents report significant p-values on zero-effect data 54% to 98% of the time, and corrects for it by replaying
  the agent on subsamples.
- **Agent-Agnostic Inference** (Wang, Huang, Guo and Heng; arXiv 2612.30056) tests a null hypothesis by rerunning the
  whole agent analysis on re-randomised assignments, with a sequential variant that needs fewer runs. This package
  shares the agent's replies between the reruns.
- **Thresholdout** (Dwork, Feldman, Hardt, Pitassi, Reingold and Roth; arXiv 1506.02629) answers queries through a
  noisy holdout so that adaptive analysis generalises. The view filter here plays a similar part, with relabelled
  copies in place of a holdout.
- **The Ladder** (Blum and Hardt; arXiv 1502.04585) keeps a competition leaderboard accurate when teams submit
  adaptively against one holdout, by releasing a new best score only when it beats the previous best by a margin,
  rounded to that margin; the error of the best score shown then grows only logarithmically with the number of
  submissions.
- **maxT** (Westfall and Young, 1993) controls error over a fixed list of tests; `pp.fixed_list` and the LiveClawBench
  example use it.
- **Copula** (Sun, Zheng, Chen and Xiao; arXiv 2612.00629) shares the random outputs of model calls across runs of
  an agentic system to save cost, and treats sharing as a design choice. Here the sharing is part of the test's
  proof.
- **REUSE** (Sun, Zeng, She and Wang; arXiv 2609.33180) certifies each promotion in a self-improvement loop that reuses
  one evaluation set. Search mode here tests only whether any proposed system differs from the baseline.
- **White's Reality Check** (White, 2000, *Econometrica* 68, 1097–1126) tests the null hypothesis that the best
  model found in a specification search has no predictive superiority over a benchmark, accounting for data
  snooping: one data set used more than once for inference or model selection.
- Exact tests with random permutations: Hemerik and Goeman (2018), *TEST* 27, 811–825.

## Licence and citation

Apache License 2.0 ([LICENSE](https://github.com/ben06kn-droid/pressure-points/blob/main/LICENSE), [NOTICE](https://github.com/ben06kn-droid/pressure-points/blob/main/NOTICE)). There is no paper about this package: to cite it, cite
the tagged release, `Pressure Points v0.1.1` ([CITATION.cff](https://github.com/ben06kn-droid/pressure-points/blob/main/CITATION.cff)). Changes are in [CHANGELOG.md](https://github.com/ben06kn-droid/pressure-points/blob/main/CHANGELOG.md).
