"""Rerun the checks, print their results as a table, and confirm that every figure the docs quote from them is still
the figure the code gives (no model calls).

    python scripts/checks.py            # from a clone, after pip install ".[example,test]" (about 6 minutes)
    python scripts/checks.py --full     # also C3 and the counter-example at 100 tables a setting (about 5 more)
    python scripts/checks.py --cost     # also the cost table's scripted rows (about 15 more)

Each check prints one line with its result and its rule; a check fails the run if its rule fails. The checks are the
suite's tests (tests/), a plain install of the built wheel (scripts/install_check.py), the two quickstarts and, when
examples/liveclawbench/data/v0.2.1.parquet is present, the LiveClawBench example. Then every figure the README and
docs/ quote from these runs is looked up in the text: a figure that no longer matches is printed as STALE and fails
the run, so the docs cannot drift from the code. Figures from long or external runs (the 10,000-run reads, the
audits, the Claude sessions, reviewers' simulations, the research harness) are not rerun here; the docs say where
each comes from. A figure that a mode should produce but does not (a changed output format, a script that fails) is
printed as MISSING and also fails the run.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^(C\d+|coins|plan)[:,] (.*)$")
NAMES = {
    "C1": "false positives, tables (fast)", "C2": "power, planted change", "C3": "false positives, full size",
    "C4": "reuse audit", "C5": "shared-baseline attack vs the shipped search", "C6": "false positives, search",
    "C7": "power, search", "coins": "secret coins (attacks that guess or know the seed)",
    "plan": "pp.plan against simulation",
}
LCB = ROOT / "examples" / "liveclawbench"
DATA = LCB / "data" / "v0.2.1.parquet"


FAILED = []                                            # scripts that exited with an error


def sh(args, cwd=ROOT, check=True):
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if check and p.returncode:
        FAILED.append(f"{' '.join(str(a) for a in args[1:3])} (exit {p.returncode}): {p.stderr.strip()[-300:]}")
    return p


def num(pattern, text, cast=int):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


def suite_figures(out: str) -> dict:
    g = {"C1": num(r"C1: (\d+) of 100", out), "C2": num(r"C2: (\d+) of 100", out),
         "C3": num(r"C3: (\d+) of 200", out), "C6": num(r"C6: (\d+) of 100", out),
         "C7": num(r"C7: (\d+) of 100", out), "C5a": num(r"C5: shared baseline (\d+) of 100", out),
         "C5b": num(r"shipped search (\d+) of 100", out),
         "coins_td": num(r"table attack, default seed: (\d+)", out), "coins_tk": num(r"table attack, known seed: (\d+)", out),
         "coins_sd": num(r"search attack, default seed: (\d+)", out), "coins_sk": num(r"search attack, known seed: (\d+)", out),
         "plan_c": num(r"plan, continuous: .*detected (\d+)", out), "plan_pf": num(r"plan, pass/fail: .*detected (\d+)", out),
         "plan_6": num(r"plan, 6 tasks: .*detected (\d+)", out), "plan_8": num(r"plan, 8 tasks: .*detected (\d+)", out)}
    if "C4: silent divergences 0 " in out and "C4: reruns byte-identical; replays from the log made 0 calls" in out:
        g["C4"] = "all hold"
    return {k: v for k, v in g.items() if v is not None}


def quickstart_figures() -> dict:
    g = {}
    q = sh([sys.executable, "examples/quickstart.py"]).stdout
    g["qs_null"] = num(r"nothing changed: a change detected in (\d+) of 100", q)
    g["qs_changed"] = num(r"B better at code: a change detected in (\d+) of 10", q)
    block = q.split("for example:")[1].split("\n\n")[0] if "for example:" in q else ""
    lines = [l.strip() for l in block.strip().splitlines()]
    if len(lines) >= 5:
        g["qs_line1"], g["qs_line3"], g["qs_line5"] = lines[0], lines[2], lines[4]
        g["qs_line2"] = lines[1].split("the agent's note:")[0] + "the agent's note: ..."
    s = sh([sys.executable, "examples/quickstart_search.py"]).stdout
    g["qss_null"] = num(r"no variant better: a change detected in (\d+) of 10", s)
    g["qss_better"] = num(r"variant 3 better: a change detected in (\d+) of 10", s)
    return {k: v for k, v in g.items() if v is not None}


def liveclawbench_figures() -> dict:
    """The example's figures; needs the downloaded data (examples/liveclawbench/README.md)."""
    g = {}
    runs_csv = LCB / "data" / "v0.2.1.runs.csv"
    m = sh([sys.executable, "measures.py", str(DATA), str(runs_csv)], cwd=LCB).stdout
    g["lcb_kept"] = num(r"(\d+) runs kept", m)
    f = sh([sys.executable, "fixed_list.py", str(runs_csv), str(LCB / "out")], cwd=LCB).stdout
    for key, label in (("plain", "plain report"), ("bonf", "Bonferroni"), ("maxT", "maxT")):
        g[f"{key}_same"] = num(label + r"\s+flags (\d+) of 51", f)
        g[f"{key}_up"] = num(label + r"\s+flags \d+ of 51 same-model pairs, (\d+) of 5", f)
    code = (
        "import sys, warnings\nwarnings.simplefilter('ignore')\nsys.path.insert(0, '.')\n"
        "import pressure_points as pp\nfrom pressure_points.scripted import Greedy\nimport fixed_list, table\n"
        "runs = table.load_runs('data/v0.2.1.runs.csv'); n = {'same': 0, 'upgrade': 0}; calls = full = 0\n"
        "for i, (spec, res, _) in enumerate(fixed_list.all_comparisons(runs, copies=99)):\n"
        "    r = pp.certify(table.comparison(runs, spec['a'], spec['b'], spec['run_a'], spec['run_b']),\n"
        "                   Greedy(max_reports=60), twins=19, copies=199, seed=i, unsafe_in_process=True)\n"
        "    n[spec['kind']] += r.change_detected; calls += r.calls; full += r.full_rerun_calls\n"
        "print('scripted', n['same'], n['upgrade'], calls, full)\n")
    s = sh([sys.executable, "-c", code], cwd=LCB).stdout
    m = re.search(r"scripted (\d+) (\d+) (\d+) (\d+)", s)
    if m:
        g["sc_same"], g["sc_up"], g["sc_calls"], g["sc_full"] = map(int, m.groups())
        g["sc_pct"] = f"{100 * g['sc_calls'] / g['sc_full']:.1f}"
    sys.path.insert(0, str(LCB))
    from fixed_list import UPGRADES
    certified = 0
    for a, b in UPGRADES:
        out = sh([sys.executable, "run.py", "--data", str(DATA), "--a", a, "--b", b, "--seed", "0"], cwd=LCB).stdout
        certified += "maxT-adjusted p" in out and "(certified)" in out
    g["seed0"] = "each match" if certified == len(UPGRADES) else f"{certified} of {len(UPGRADES)} match"
    return {k: v for k, v in g.items() if v is not None}


def counterexample_figures() -> dict:
    out = sh([sys.executable, "examples/counterexample.py", "--tables", "100"]).stdout
    g, named = {}, 0
    for shift, key in (("0.00", "0"), ("1.00", "1"), ("1.50", "15"), ("2.00", "2")):
        m = re.search(shift + r"\s+(\d+) of 100\s+(\d+) of 100\s+(\d+) of 100\s+(\d+) of", out)
        if m:
            g[f"cx{key}_c"], g[f"cx{key}_l1"], g[f"cx{key}_l2"] = map(int, m.groups()[:3])
            named += int(m.group(4))
    if len(g) == 12:
        g["cx_named"] = "none" if named == 0 else str(named)
    return g


def cost_figures() -> dict:
    """The cost table's scripted rows, rerun with fixed seeds: 10000..11999 at K = 19, 20000..20049 at K = 9 and 39
    (and for "one candidate better" at every K), 40000..40199 at K = 99."""
    import warnings
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "tests"))
    import null_read as nr
    from pressure_points.scripted import HillClimber

    def agg(rows, twins):
        calls = sum(r["calls"] for r in rows) / sum(r["full_calls"] for r in rows)
        runs = (sum(r["runs"] for r in rows) / sum(r["full_runs"] for r in rows)) if rows[0]["runs"] else None
        stray = sum(r["twins_left_path"] for r in rows) / (twins * len(rows))
        length = sum(r["full_calls"] for r in rows) / len(rows) / (twins + 1)
        return calls, runs, stray, length

    rec = nr.record
    t = {19: agg([rec(nr.table_run(k), "", k, 19) for k in range(10000, 12000)], 19)}
    n = {19: agg([rec(nr.search_run(HillClimber(), k), "", k, 19) for k in range(10000, 12000)], 19)}
    b = {}
    for tw in (9, 39):
        t[tw] = agg([rec(nr.table_run(k, tw), "", k, tw) for k in range(20000, 20050)], tw)
        n[tw] = agg([rec(nr.search_run(HillClimber(), k, tw), "", k, tw) for k in range(20000, 20050)], tw)
    for tw in (9, 19, 39):
        b[tw] = agg([rec(nr.search_run(HillClimber(), k, tw, better=3), "", k, tw) for k in range(20000, 20050)], tw)
    t[99] = agg([rec(nr.table_run(k, 99), "", k, 99) for k in range(40000, 40200)], 99)
    pc = lambda x: f"{100 * x:.1f}%"

    def rng(d):
        lo, hi = round(100 * min(v[2] for v in d.values())), round(100 * max(v[2] for v in d.values()))
        return f"{lo}% to {hi}%" if lo != hi else f"{lo}%"
    g = {"t_row": f"| 9 / 19 / 39 / 99 | {round(t[19][3])} | {rng(t)} | " + " / ".join(pc(t[k][0]) for k in (9, 19, 39, 99)),
         "n_row": f"| 9 / 19 / 39 | {round(n[19][3])} | {rng(n)} | " + " / ".join(pc(n[k][0]) for k in (9, 19, 39))
         + " | " + " / ".join(pc(n[k][1]) for k in (9, 19, 39)),
         "b_row": f"| 9 / 19 / 39 | {round(b[19][3])} | {rng(b)} | " + " / ".join(pc(b[k][0]) for k in (9, 19, 39))
         + " | " + " / ".join(pc(b[k][1]) for k in (9, 19, 39))}
    for k in (19, 39, 99):
        g[f"abs{k}"] = f"| {k} | {1 / (k + 1):.2g} | {pc(t[k][0])} | {t[k][0] * (k + 1) - 1:.1f} | {k} |"
    g["abs_text"] = (f"{t[19][0] * 20 - 1:.1f} extra sessions for the scripted analyst on synthetic null tables "
                     f"({pc(t[19][0])}) and {n[19][0] * 20 - 1:.1f} for the scripted hill-climber in a null search "
                     f"({pc(n[19][0])})")
    return g


# Every figure the docs quote from the runs above. ("row", file, the row's first cell, its last cell's start) checks a
# table row of docs/results.md; ("text", file, text) checks that the text appears (line breaks count as spaces).
DOCS = [
    ("row", "docs/results.md", "False positives, fast", "{C1} of 100,"),
    ("row", "docs/results.md", "A planted change", "{C2} of 100"),
    ("row", "docs/results.md", "False positives, full size", "{C3} of 200"),
    ("row", "docs/results.md", "Reuse audit", "{C4}"),
    ("row", "docs/results.md", "Shared-baseline attack", "{C5a}; {C5b}"),
    ("row", "docs/results.md", "Hill-climber, null", "{C6} of 100"),
    ("row", "docs/results.md", "Hill-climber, one better candidate", "{C7} of 100"),
    ("row", "docs/results.md", "Scripted analyst on LiveClawBench",
     "{sc_same} of 51; {sc_up} of 5 ({sc_calls:,} of {sc_full:,} calls, {sc_pct}%)"),
    ("row", "docs/results.md", "Secret coins: attacks that guess the seed", "{coins_td}; {coins_sd}"),
    ("row", "docs/results.md", "Secret coins: the same attacks knowing the seed", "{coins_tk}; {coins_sk} ("),
    ("row", "docs/results.md", "`pp.plan`", "{plan_c:,}; {plan_pf:,}"),
    ("row", "docs/results.md", "`pp.plan`, few tasks", "{plan_6:,}; {plan_8:,}"),
    ("text", "docs/results.md", "| the suite's full-size check, now | fixed | 0..199 | {C3} of 200 |"),
    ("text", "README.md", "**{C5a} against {C5b}:**"),
    ("text", "docs/theory.md", "{C5a} of 100 null searches against a shared-baseline design, and in {C5b} of 100"),
    ("text", "docs/protocol.md", 'it detected a "change" in {C5a} of 100 null searches against a shared baseline, and '
                                 "{C5b} of 100 against the shipped search"),
    ("text", "docs/results-guide.md", "With the shipped seeds it prints {qs_null} of 100 and {qs_changed} of 10."),
    ("text", "docs/results-guide.md", "{qs_line1}"), ("text", "docs/results-guide.md", "{qs_line2}"),
    ("text", "docs/results-guide.md", "{qs_line3}"), ("text", "docs/results-guide.md", "{qs_line5}"),
    ("text", "docs/results-guide.md", "It prints {qss_null} of 10 and {qss_better} of 10,"),
    ("text", "docs/results.md", "{lcb_kept} runs kept"),
    ("text", "docs/results.md", "a plain report at p < 0.05 flags a change in {plain_same} of 51; Bonferroni in "
                                "{bonf_same} of 51; maxT over the list in {maxT_same} of 51"),
    ("text", "docs/results.md", "maxT certifies a change in {maxT_up} of 5, and so does Bonferroni"),
    ("text", "docs/results.md", "and `--seed 0`, {seed0} a cell the fixed list certifies"),
    ("text", "README.md", "flags a change in {plain_same} of 51 comparisons"),
    ("text", "README.md", "flags {bonf_same} of 51 and still catches all {bonf_up} upgrades"),
    ("text", "docs/results.md", "certify {cx0_c}, {cx1_c}, {cx15_c} and {cx2_c} of 100; list 1 {cx0_l1}, {cx1_l1}, "
                                "{cx15_l1} and {cx2_l1}; list 2 {cx0_l2}, {cx1_l2}, {cx15_l2} and {cx2_l2}."),
    ("text", "docs/results.md", "certify named a changed cell in {cx_named} of its detections"),
    ("text", "docs/faq.md", "a tenth of the tasks in {cx1_l2} of 100 tables, against {cx1_c} for `certify`"),
    ("text", "README.md", "detected at 1 sd in {cx1_l2} of 100 tables by a fixed list over every measure in every "
                          "group, and in {cx1_c} of 100 by `certify`"),
    ("text", "docs/results.md", "| Tables, scripted analyst, synthetic nulls (J = 199) {t_row} |"),
    ("text", "README.md", "| Tables, scripted analyst, synthetic nulls (J = 199) {t_row} |"),
    ("text", "docs/results.md", "| Search, scripted hill-climber, nothing better (J = 99) {n_row} |"),
    ("text", "README.md", "| Search, scripted hill-climber, nothing better (J = 99) {n_row} |"),
    ("text", "docs/results.md", "| Search, scripted hill-climber, one candidate better (J = 99) {b_row} |"),
    ("text", "README.md", "| Search, scripted hill-climber, one candidate better (J = 99) {b_row} |"),
    ("text", "README.md", "{abs19}"), ("text", "README.md", "{abs39}"), ("text", "README.md", "{abs99}"),
    ("text", "README.md", "{abs_text}"),
]


def doc_keys() -> set:
    keys = set()
    for d in DOCS:
        keys |= set(k.split(":")[0] for k in re.findall(r"\{(\w+)(?::[^}]*)?\}", d[3] if d[0] == "row" else d[2]))
    return keys


def needed(key: str, full: bool, cost: bool, lcb: bool) -> bool:
    """Whether this mode must produce the figure."""
    if key == "C3" or key.startswith("cx"):
        return full
    if key in ("t_row", "n_row", "b_row") or key.startswith("abs"):
        return cost
    if key in ("lcb_kept", "seed0") or key.startswith(("plain_", "bonf_", "maxT_", "sc_")):
        return lcb
    return True


def check_docs(got: dict):
    flat = {p: " ".join((ROOT / p).read_text().split()) for p in {d[1] for d in DOCS}}
    rows = {}
    for line in (ROOT / "docs/results.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 1:
            rows.setdefault(cells[0], cells[-1])
    checked, stale = 0, []
    for d in DOCS:
        try:
            want = (d[3] if d[0] == "row" else d[2]).format(**got)
        except KeyError:
            continue                                   # not measured in this mode
        checked += 1
        if d[0] == "row":
            ok = rows.get(d[2], "").startswith(want)
            where = f"{d[1]}, row '{d[2]}'"
        else:
            ok = " ".join(want.split()) in flat[d[1]]
            where = d[1]
        if not ok:
            stale.append(f"STALE: {where} should say: {want}")
    return checked, stale


def main():
    args = [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", str(ROOT / "tests")]
    if "--full" in sys.argv:
        args += ["-m", "not audit"]
    try:
        import pytest  # noqa: F401
    except ImportError:
        print('the checks need pytest: pip install ".[example,test]"')
        return 2
    p = sh(args, check=False)
    rows = []
    for line in p.stdout.splitlines():
        m = LINE.match(line.strip())
        if m:
            name, rest = m.groups()
            rows.append((name, NAMES.get(name, ""), rest))
    inst = sh([sys.executable, str(ROOT / "scripts" / "install_check.py")], check=False)
    ok = inst.returncode == 0
    rows.append(("install", "the built wheel, installed with no extras into a fresh environment",
                 ("imports and runs every public function" if ok else "FAILED") + " (rule: no error)"))
    if not ok:
        FAILED.append("scripts/install_check.py:\n      " + "\n      ".join((inst.stdout + inst.stderr).strip()
                                                                         .splitlines()[-12:]))
    w = max((len(n) for n, _, _ in rows), default=5)
    print(f"{'check':<{w}}  what it tests / result")
    for name, what, rest in rows:
        print(f"{name:<{w}}  {what}\n{'':<{w}}    {rest}")
    tail = [l for l in p.stdout.splitlines() if re.search(r"\d+ (passed|failed)", l)]
    print()
    print(tail[-1] if tail else p.stdout[-2000:] + p.stderr[-2000:])
    if p.returncode and any(l.startswith("FAILED") for l in p.stdout.splitlines()):
        print("FAILED:", *[l for l in p.stdout.splitlines() if l.startswith("FAILED")], sep="\n  ")

    got = suite_figures(p.stdout)
    got.update(quickstart_figures())
    if DATA.exists():
        got.update(liveclawbench_figures())
    else:
        print(f"LiveClawBench figures not checked: no {DATA.relative_to(ROOT)} (examples/liveclawbench/README.md)")
    if "--full" in sys.argv:
        got.update(counterexample_figures())
    if "--cost" in sys.argv:
        got.update(cost_figures())
    checked, stale = check_docs(got)
    full, cost, lcb = "--full" in sys.argv, "--cost" in sys.argv, DATA.exists()
    missing = sorted(k for k in doc_keys() if k not in got and needed(k, full, cost, lcb))
    print(f"\ndocs: {checked} figures checked against the README and docs/, {len(stale)} stale, {len(missing)} missing")
    for s in stale:
        print("  " + s)
    for k in missing:
        print(f"  MISSING: figure {k!r} was not produced by this run")
    for f in FAILED:
        print(f"  FAILED: {f}")
    return p.returncode or (1 if stale or missing or FAILED else 0)


if __name__ == "__main__":
    raise SystemExit(main())
