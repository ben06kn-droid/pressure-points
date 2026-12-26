# Security and the sandbox

[Back to the README](../README.md)

## Out of scope

The guarantee is against search, not against gaming the test. **Covered:** any agent that is a function of what it is
shown, whatever it explores and however much (trying many things and keeping the best included), with programs that
use only the data they are given, on runs of your systems that do not affect each other ([theory.md](theory.md),
section 2). **Not covered:** an agent or program that attacks the test, systems whose runs carry state from one to
the next or whose timing the agent can see, and data or evaluators that break the rules in [protocol.md](protocol.md).
The sandbox and the secret order of the sessions reduce these channels; they do not remove them.

The channels the audits found and could not close, with the rates measured on null data (no real difference, so
every detection is a false positive; the level allows 5%, 2 of 40). Each is in the test suite, marked out of scope,
and was measured over 40 null runs:
- **Timing visible to the agent.** In a search, systems whose run time depends on their outcome: an agent that timed
  its replies was detected in 24 of 40 null searches, and one that read timestamps on the shared path in 16 of 40.
- **Runs that carry state from one to the next.** An evaluator that keeps one prompt-cache slot, so a run is faster
  when the same system ran just before: 38 of 40 null searches, and 38 of 40 null tables run the same way. A cached
  or fixed-seed evaluator: 36 and 37 of 40 null searches (certify warned in all 40 runs of each).
- **Leftover state across certify calls on the same data.** On macOS, an earlier call's reply-log size, which the
  agent's replies set, read by a program at a guessed path: 12 of 40 null tables over four calls. The attack sets the
  size by copying the package's log layout, which has changed since it was written, and its own check that the size
  carries the intended bits failed in all 40 runs; the auditors had 8 of 10 on the older layout, so 12 of 40
  understates the channel. Shared memory did the same in 15 of 15 to 20 of 20 before the sandbox denied it (0 of 200
  in each of the seven regression checks now).
- **The file system.** On macOS, which pages of a file are in the operating system's cache (`mincore`): candidates
  passed their outcomes to the agent's programs this way, 18 of 20 null searches (20 runs: the script's bank of
  cached pages lasts about 20 a process).
- **Code that can read the seed.** An evaluator that executes candidate code in the certify process: 195 of 200 (below).
  The reply log and `result.record` hold the seed.
- **A program that tells its own run from a reference copy** (by the clock, say) can make every session stray. The
  level held in the audits, but no saving is claimed and a call can cost a full rerun.
- **Data and evaluators that break the protocol's rules.** Columns that are not negated bit for bit: log(B/A),
  centred and clipped columns, 40 of 40 null tables each; a relative change, 23 of 40. One run used in two rows: 40 of
  40; a task listed twice: 39 of 40; variants each minus the same baseline run, as columns: 35 of 40 with 120 tasks
  and 5 variants (4 of 40 with 40 tasks and 3). An evaluator that refuses candidates on early outcomes, or reports
  pass rates in its error text: 11 and 5 of 40 null searches.

With an agent you do not trust: one certify call per question and data, reply logs in a directory programs cannot
reach (`sandbox_user=` and a log directory of mode 0700), candidates on another machine than the agent's programs, or
each call on a fresh machine or virtual machine.

## Platforms

**Linux and macOS; on Windows, use WSL.** On native Windows the package refuses to import, with that message.
**Tested on** (the whole suite and the quickstart, on GitHub Actions and locally):
- macOS, Python 3.11 to 3.14: passes with the built-in sandbox.
- Ubuntu 22.04, Python 3.11 to 3.13 (bubblewrap 0.6.1): passes with the sandbox.
- Ubuntu 24.04, Python 3.11 to 3.13 (bubblewrap 0.9.0): the default settings stop bubblewrap from starting, so
  `certify` stops with `SandboxUnavailable`; with user namespaces allowed (option 2 below) everything passes.
- A `python:3.12-slim` container: no bubblewrap, so `certify` stops with `SandboxUnavailable` and says it looks like a
  container; the quickstart passes with `--in-process` (option 3 below). Python 3.11 or later (on macOS, the command is usually `python3`; inside the
activated environment, `python` works).

## When there is no sandbox

**The sandbox.** The agent's programs run in the operating system's sandbox: `sandbox-exec`, which ships with macOS,
or `bubblewrap` on Linux. If none works, `certify` stops with `SandboxUnavailable` and says why. Then do one of these:
1. **Install bubblewrap** (Linux): `sudo apt install bubblewrap` on Debian and Ubuntu, `sudo dnf install bubblewrap`
   on Fedora.
2. **Let it start** (Linux): if bubblewrap is installed but cannot start, the system blocks the unprivileged user
   namespaces it needs (Ubuntu 23.10 and later do by default). An administrator can allow them, for example with
   `sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0`, which loosens a system-wide protection.
3. **Already inside a container or virtual machine** that you treat as the boundary: pass `unsafe_in_process=True`
   to `certify`. The agent's programs then run inside your Python process with no sandbox of their own: they can read
   and do anything that process can.

The quickstarts run their scripted analysts in your process to stay fast, except the 10 changed comparisons in
`quickstart.py`, whose programs go through the sandbox to show that it works; pass `--in-process` to run those in
your process too (inside a container).

## The agent's code runs on your machine

> The agent's programs are executed on your machine, for the real session and for up to J = 199 reference copies
> each look. Run it in a sandbox, on a machine or account with nothing you would not hand to the model.

**What the default sandbox does.** Each program runs in a fresh Python process with an environment built from
nothing, so no API key or other variable is inherited.
- **macOS:** `sandbox-exec`. No network. File contents can be read only in the Python installation and its packages
  (the interpreter's folder and the virtual environment), the package's own code, a scratch directory, and two system
  files Python needs to start (`/usr/lib/libffi-trampolines.dylib` and `/dev/null`). System libraries load from the
  operating system's shared cache. So `/etc`, your home folder, your data and the repository are not readable. File
  names and sizes stay visible for paths a program can guess (no directory can be listed except `/`), and so do paths the
  program is given, such as the interpreter's own path (which may
  contain your user name); constant text a program prints reaches the agent. Some modules cannot be imported
  inside the sandbox because they load libraries from elsewhere (with Homebrew's Python, `ssl` and `sqlite3`), and
  time-zone data is not readable. Writes files only to the scratch directory, which is deleted afterwards. No POSIX
  shared memory or semaphores, no attaching to, reading or looking up System V shared memory, and no system services
  (mach lookups): without these denials a program could
  leave state for a program in a later certify call (shared memory survives the process) or write outside the
  sandbox through the preferences daemon, and a test showed both. A program cannot start a process either (a child
  that outlived the run could hold state for a later one). State kept across calls on the same data would let
  a program pick out the real session (the real data are the one copy two calls share). One gap is known: a program
  can still create a System V shared-memory segment, which stays until the machine restarts (`ipcrm` removes it).
  It cannot be attached, read or found again from the sandbox, so no reviewer could carry data through it; whether
  the number of such segments could be counted by a later program has not been tested. Two channels across calls
  remain on macOS, file sizes and dates at guessed paths, and the file cache ("Out of scope", above).
- **Linux:** `bubblewrap` (install it: `apt install bubblewrap`). Every namespace is unshared, so there is no network.
  Read-only binds of the system libraries, the interpreter and the package; nothing else exists in the namespace. A
  private `/tmp` and one writable directory. The process dies with its parent. Tested on Ubuntu 22.04, and on Ubuntu
  24.04 with unprivileged user namespaces allowed (option 2 above).
- **On both:** a per-program timeout, and an optional separate user account (`sandbox_user=`, through `sudo -n -u`) as
  a second layer.
- **When the sandbox cannot run, it fails loudly.** `certify` starts a test program in the sandbox before anything
  else and raises `SandboxUnavailable` if the sandbox is missing (on Linux, no `bubblewrap`), cannot start, or cannot
  run Python. On any other system it refuses too. It never runs agent code unsandboxed unless you pass
  `unsafe_in_process=True`, which exists only for code you wrote yourself, such as the scripted analysts.
- **The coins' seed stays out of reach.** It is drawn in your process and never sent to a program: not in the task
  line, a shown line, the environment, or any file a program can read (a test checks each). The reply log holds it,
  so `certify` refuses a log inside a directory the sandbox can read; keep the log and `result.record` where the
  agent cannot read them. With `unsafe_in_process=True` a program shares your process and could read the seed from
  memory, which is one more reason to use it only for code you wrote.
- **A log cut back is a log that cannot be finished.** A rerun with the same log replays it and never asks the agent
  anything new: a log whose call stopped early, or that was cut back, has no last line and stops with
  `pp.ReplayDiverged` before any session runs, and a replay whose sessions take another path through the stored
  replies stops at the end, when their transcripts do not match the hash the last line holds ([protocol.md](protocol.md),
  "Replay"). Otherwise cutting a log back, or simply rerunning it, would draw new results on the same coins until one
  passed.
- **The sandbox is a safeguard, not a security boundary.** A kernel exploit, or a side channel it does not cover, is
  out of scope. For agents you do not trust, run the whole thing in a container or a virtual machine.

## Your evaluator runs the agent's candidates

In search mode, a candidate is whatever JSON your `run(system, example)` accepts, and an autoresearch loop often
makes it a program: a prompt template, a patch, a function. **The sandbox covers only the programs the agent runs
through `code` actions. It does not cover `run`.** If `run` executes a candidate's code, that code runs wherever
`run` runs it.

- **Inside the certify process (for example `exec(system["code"])` in `run`) it breaks the test.** The code can walk
  up the call stack to certify's own objects, read the secret seed and the real data, compute every twin's score,
  and pass the answer back to the agent: through an exception's text (a refused comparison shows "run raised ...: "
  and the first 300 characters to every session), through its outcomes, or through whether `run` succeeds. In a
  test, an evaluator that did this was detected in 195 of 200 null searches. This is the same exposure as
  `unsafe_in_process=True`, through a door the package cannot close: it never sees what `run` does.
- **What to do:** execute candidate code in a separate process, under the same kind of sandbox as the agent's
  programs (no network, no access to the certify process, the reply log or your files), and pass back only the
  outcome number. The package's own sandbox (`pressure_points.sandbox.command` and `environment`, a fresh scratch
  directory per run) is the least you should use, and it is not enough against a hostile agent: on macOS a reviewer's
  candidate, run in it, passed its outcomes to the agent's programs through the operating system's file cache (which
  pages of a file are in memory, readable with `mincore`), and the real session was detected in 18 of 20 null
  searches. No sandbox on one machine closes every such channel. For an agent you do not trust, run the candidates
  on another machine or virtual machine than the agent's programs. A plain subprocess is not enough: it can write files the agent's
  programs can read (the Python installation, for one) or leave state in shared memory, and reviewers used exactly
  that to hand a candidate's outcomes, or the order its runs were made in, to the agent's programs (15 of 15 to 19 of
  20 null searches detected before the macOS sandbox denied shared memory). Never pass it the reply log,
  `result.record`, or anything derived from the seed.
- **Even then, the outcome is the agent's channel.** The candidate decides what `run` returns, so a candidate that
  can see anything labelled (which version is which, the other system's outputs, files of earlier runs) can carry it
  into its outcome. Give it only the example.
