# Changelog

## 0.1.1 (2026-12-26)

- scipy is now a core dependency. `pp.plan` and `pp.fixed_list` need it, and `import pressure_points` failed without
  it, because it was listed only in the `example` and `test` extras. 0.1.0 was tagged on GitHub but never published
  to PyPI, because a plain install of it could not be imported.
- `scripts/install_check.py` builds the wheel, installs it with no extras into a fresh environment and calls every
  public function once. It runs in the test workflow as its own job and in `scripts/checks.py`.
- The README installs the package with `pip install pressure-points`; cloning the repository is for the examples and
  the checks.

## 0.1.0 (2026-12-26)

First release.
- `certify` for a paired comparison already run (`Table`) or a search run as the agent asks (`Search`).
- Relabelled twins, the view filter with relabelled reference copies and a look budget, and a reply store with an
  append-only log, so a rerun makes no agent calls.
- Agent programs run in the operating system's sandbox (macOS `sandbox-exec`; Linux `bubblewrap`). A sandbox that is
  missing or cannot run Python raises `SandboxUnavailable` with the ways forward; agent code never runs unsandboxed by
  default. Tested on macOS and Ubuntu 22.04; on Ubuntu 24.04 bubblewrap needs unprivileged user namespaces allowed.
  Native Windows is refused (use WSL).
- A program that times out on the first reference copy is a timeout for every session; the other copies are not
  run, so a hung program costs one `timeout_s`.
- The coins are secret: `seed=None` (the default) draws a fresh 128-bit seed for each call from the operating system,
  and every stream (twins, reference copies, evaluation references, a search's run order) is derived from it by
  HMAC-SHA256. The seed is saved in `result.record` and as the reply log's first line, so a rerun from the log replays
  the same test; a different seed, a log without one, or a log the sandbox could read is refused.
- The reply log records the question (settings, agent version, a hash of the data) and refuses a rerun that asks
  another one; a search's log that already holds replies is refused (a search is never replayed). (Found by a
  fresh user: with more twins the same log replayed every reply and gave a new p.)
- The system prompt says `pp` and `np` are already defined in a program and must not be imported.
- A program's timeout is raised only while the program runs: a repeat of the alarm that landed in the kernel's own
  handling, after the program had ended, escaped `certify` on a slow machine. (Found by a
  reviewer: with the public default seed an agent could compute the twins' signs; 40% false positives in null
  searches.)
- Search mode reruns the incumbent for every comparison; no run is used in two comparisons.
- Search mode warns, loudly and in the summary's first lines, when runs give identical, non-constant outcome vectors
  (one system in two comparisons, two systems, or a candidate and its incumbent) more often than chance:
  deterministic, cached and fixed-seed evaluation is not supported. (Found by a reviewer: one deterministic system
  submitted under two names, against a baseline with constant outcomes, was detected in 51 of 100 null searches with
  no warning.)
- `pp.compare` (two versions, the paired sign-flip test; exact for 16 tasks or fewer), `pp.fixed_list` (maxT over
  cells fixed in advance) and `pp.plan` (the smallest gain detectable half the time, and the tasks or reruns a target
  needs), built on the LiveClawBench example's fixed-list core.
- `scripts/checks.py` reruns the checks, prints them as a table, and fails if a figure the README or docs
  quote from them no longer matches (`--full` adds C3 and the counter-example, `--cost` the cost table).
- Scripted analysts (greedy, hostile, hill-climber, shared-baseline attacker) for tests and quickstarts.
- A Claude API client (`pressure_points.models.anthropic`), off unless `allow_calls=True`, with a call cap.
- The LiveClawBench worked example, with the fixed-list baseline.
- The guarantee is stated as against search, not against gaming the test: README, docs/theory.md (everything a
  session learns about the labels must come through the package) and docs/security.md ("Out of scope", with the
  rates the audits measured). Every audit attack is a test, marked in scope (within its band) or out of scope.
- Before release, three rounds of adversarial audit (21 agents, local only). What changed:
  - The shared path runs first, then the real session and its twins in a secret random order drawn from the seed,
    so a clock, memory within a call, call caps and evaluator budgets cannot single out the real session in a table.
  - compare and fixed_list refuse infinite values, never report an infinite difference, and count a NaN statistic
    against the observed result; compare reads a DataFrame one row per task, refuses a dict, refuses a difference
    beyond float64's range, and warns when one version has more runs on every task where the counts differ.
  - A rerun from a log never asks the agent, and must reproduce a hash of every session's transcript, or it stops
    with `pp.ReplayDiverged`; a log whose call stopped early is never replayed; a replay keeps the seed's origin.
  - Warnings for an evaluator whose outcomes repeat exactly across comparisons, and for a column whose non-zero
    values all have one sign.
  - The macOS sandbox also denies POSIX and System V shared memory, semaphores, system services and fork.
  - The docs state the rules the audits broke (exact negation, one run per row, no state carried between runs,
    evaluators whose refusals do not depend on outcomes, candidate code isolated from the agent's programs) and the
    channels that remain (docs/security.md).
- An example, `examples/counterexample.py`: a change on a tenth of the tasks, certify with the scripted analyst
  against two fixed lists. As shipped the analyst's 34 looks never reach the group cells, and it does no better
  than the list of whole-data cells.
- docs/finance.md: planned work, linked from the README's Planned section.
- docs/faq.md: short answers to common questions, linked from the README.
