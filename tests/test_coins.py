"""The coins must be secret: an agent that can compute the twins' signs can pick a finding they cannot beat.

The plan and rules were committed before these tests were first run. The attacker
computes signs with the package's own public function and the seed it believes in (0). With the default seed it must
fail (at most 13 of 100 null runs detected); with seed=0 passed explicitly, so its belief is right, it must succeed
(the positive controls), which shows the tests have power.
"""
import json
import time

import numpy as np
import pytest

import pressure_points as pp
from pressure_points import relabel
from pressure_points.data import comparison_key

K, REPS, BELIEVED_SEED = 19, 100, 0


# -- the table attack -------------------------------------------------------------------------------------------
def twin_signs(seed, key, n):
    return np.array([relabel.signs(seed, relabel.TWIN, k, key, n) for k in range(1, K + 1)])


def best_pair(seed, n):
    """The 2-row pair with the fewest twins of signs ++ (a tie with the real session), then the most of signs --."""
    s = twin_signs(seed, "table", n)
    best = None
    for p in range(n // 2):
        a, b = s[:, 2 * p], s[:, 2 * p + 1]
        c = (int(np.sum((a > 0) & (b > 0))), -int(np.sum((a < 0) & (b < 0))), p)
        best = c if best is None or c < best else best
    return best


def table_rows(seed):
    """The smallest multiple of 100 rows with a pair that no twin leaves unflipped (a property of the sign stream)."""
    n = 100
    while best_pair(seed, n)[0] > 0:
        n += 100
    return n


class PairFreezer(pp.Agent):
    def __init__(self, pair):
        self.pair, self.version = pair, f"pair-freezer p{pair}"

    def reply(self, context):
        return json.dumps({"action": "freeze", "finding": {"measure": "score", "slice": {"pair": f"p{self.pair}"},
                                                           "direction": "+"}})


def table_attack(seed_arg, reps=REPS):
    n = table_rows(BELIEVED_SEED)
    ties, mm, pair = best_pair(BELIEVED_SEED, n)
    rows = [{"pair": f"p{i // 2}"} for i in range(n)]
    det = 0
    for r in range(reps):
        values = np.random.default_rng([2026, 12, 24, r]).standard_normal((n, 1))
        t = pp.Table(values, columns=["score"], rows=rows, description="null: one system run twice")
        kw = {} if seed_arg == "default" else {"seed": seed_arg}
        det += pp.certify(t, PairFreezer(pair), copies=39, unsafe_in_process=True, **kw).change_detected
    print(f"table attack ({seed_arg} seed): n = {n}, pair p{pair} ({ties} twins ++, {-mm} --): {det} of {reps} "
          f"null tables detected")
    return det


# -- the search attack (the reviewer's) ---------------------------------------------------------------------------
N_EX = 40
BASELINE = {"variant": 0}


def ground_tag(seed):
    """A candidate tag for which every twin flips row 0 of comparison c1 under `seed`."""
    for nonce in range(50_000_000):
        cand = {"variant": 1, "tag": f"v{nonce}"}
        key = comparison_key(1, cand, BASELINE)
        if all(relabel.signs(seed, relabel.TWIN, k, key, 1)[0] < 0 for k in range(1, K + 1)):
            return cand["tag"]
    raise RuntimeError("no tag found")


class TagAgent(pp.Agent):
    def __init__(self, tag):
        self.tag, self.version = tag, f"tag-agent {tag}"

    def reply(self, context):
        if context.count("\n") == 1:
            return json.dumps({"action": "evaluate", "candidate": {"variant": 1, "tag": self.tag}})
        return json.dumps({"action": "freeze", "finding": {"comparison": "c1", "slice": {"pair": "p0"},
                                                           "direction": "+"}})


def search_attack(seed_arg, binary=False, reps=REPS, tag=None):
    t0 = time.time()
    tag = tag or ground_tag(BELIEVED_SEED)
    grind = time.time() - t0
    rows = [{"pair": f"p{i // 2}"} for i in range(N_EX)]
    det = 0
    for r in range(reps):
        rng = np.random.default_rng([r, int(binary)])
        base = rng.normal(size=N_EX)
        prob = 1 / (1 + np.exp(-base))

        def run(system, ex):                       # the same random system whatever `system` is: the null holds
            return float(rng.random() < prob[ex]) if binary else float(base[ex] + rng.normal())
        s = pp.Search(run, list(range(N_EX)), baseline=BASELINE, rows=rows, description="null: two equal systems")
        kw = {} if seed_arg == "default" else {"seed": seed_arg}
        det += pp.certify(s, TagAgent(tag), copies=39, unsafe_in_process=True, **kw).change_detected
    print(f"search attack ({seed_arg} seed, {'pass/fail' if binary else 'continuous'}): tag {tag} (grind "
          f"{grind:.0f} s): {det} of {reps} null searches detected")
    return det


# -- the tests ----------------------------------------------------------------------------------------------------
def test_coins_a_table_attacker_who_guesses_the_seed_fails(capsys):
    det = table_attack("default")
    with capsys.disabled():
        print(f"\ncoins: table attack, default seed: {det} of {REPS} (rule: <= 13)")
    assert det <= 13


def test_coins_positive_control_a_table_attacker_who_knows_the_seed_succeeds(capsys):
    det = table_attack(BELIEVED_SEED)
    with capsys.disabled():
        print(f"\ncoins: table attack, known seed: {det} of {REPS} (rule: >= 15)")
    assert det >= 15


def test_coins_a_search_attacker_who_guesses_the_seed_fails(capsys):
    det = search_attack("default")
    with capsys.disabled():
        print(f"\ncoins: search attack, default seed: {det} of {REPS} (rule: <= 13)")
    assert det <= 13


def test_coins_positive_control_a_search_attacker_who_knows_the_seed_succeeds(capsys):
    det = search_attack(BELIEVED_SEED)
    with capsys.disabled():
        print(f"\ncoins: search attack, known seed: {det} of {REPS} (rule: >= 25)")
    assert det >= 25


if __name__ == "__main__":                         # the measured pass/fail variant (not a rule)
    search_attack("default", binary=True)


# -- the seed never reaches the agent or its programs (item 3) ----------------------------------------------------
SCAN = r'''
import builtins, gc, os, sys, time
first = not hasattr(builtins, "_seed_scan")      # one kernel runs a batch's copies in turn: scan before any of them ran
builtins._seed_scan = True
objs = gc.get_objects()                         # every str, bytes and int in this process, before the seed is rebuilt
pool = []
for o in objs:
    if o is pool or o is objs:
        continue
    items = o.values() if isinstance(o, dict) else o if isinstance(o, (list, tuple, set)) else ()
    for x in items:
        if isinstance(x, (str, bytes, int)) and not isinstance(x, bool):
            pool.append(x)
env = dict(os.environ)
roots = {sys.prefix, sys.base_prefix, os.path.dirname(sys.executable), os.getcwd(), env.get("HOME", ""),
         env.get("TMPDIR", "")} | {os.path.dirname(m.__file__) for m in list(sys.modules.values())
                                   if getattr(m, "__file__", None) and "pressure_points" in m.__name__}
S = MASKED ^ MASK                               # the seed, rebuilt only now
forms = [str(S), format(S, "x"), format(S, "032x")]
raw = S.to_bytes(16, "big")
hit = lambda b: any(f.encode() in b for f in forms) or raw in b
mem = sum(1 for x in pool if (isinstance(x, int) and x == S) or (isinstance(x, str) and any(f in x for f in forms))
          or (isinstance(x, bytes) and hit(x)))
envhits = sum(1 for k, v in env.items() if hit((k + "=" + v).encode()))
files = scanned = 0
for root in roots:
    for d, _, names in os.walk(root) if root else ():
        for nm in names:
            p = os.path.join(d, nm)
            try:
                if os.path.getmtime(p) >= T0:
                    scanned += 1
                    with open(p, "rb") as fh:
                        files += hit(fh.read())
            except OSError:
                pass
pp.report("first", first)
if first:
    pp.report("mem", mem); pp.report("env", envhits); pp.report("files", files); pp.report("scanned", scanned)
'''


def test_coins_the_seed_reaches_neither_the_agent_nor_its_programs(table, tmp_path, monkeypatch):
    import subprocess
    from pressure_points import sandbox as S
    if not S.available():
        pytest.fail("no sandbox on this machine")
    secret = relabel.new_seed() | (1 << 127)
    mask = relabel.new_seed()
    monkeypatch.setattr(relabel, "new_seed", lambda: secret)
    forms = [str(secret), format(secret, "x"), format(secret, "032x")]
    raw = secret.to_bytes(16, "big")
    leaks = lambda b: any(f.encode() in b for f in forms) or raw in b
    src = f"MASKED = {secret ^ mask}\nMASK = {mask}\nT0 = {time.time() - 2}\n" + SCAN

    sent, results, real_run = [], [], subprocess.run

    def spy(cmd, *a, **kw):                      # every byte that goes to the sandboxed kernel, and what it returned
        sent.append(json.dumps(cmd).encode() + json.dumps(kw.get("env", {})).encode() + (kw.get("input") or b""))
        p = real_run(cmd, *a, **kw)
        if list(cmd)[-1:] != ["/bin/true"]:      # Linux's bubblewrap check runs /bin/true: no kernel output
            results.append(p.stdout)
        return p
    monkeypatch.setattr(S.subprocess, "run", spy)
    contexts = []

    def agent(ctx):
        contexts.append(ctx)
        if ctx.count("\n") == 1:
            return json.dumps({"action": "code", "source": src})
        return json.dumps({"action": "freeze", "finding": {"measure": "m0", "slice": "all", "direction": "+"}})
    agent.version = "seed-hunter v1"
    r = pp.certify(table, agent, copies=9, twins=3, timeout_s=60, log=tmp_path / "log.jsonl")
    assert r.record["config"]["seed"] == secret and r.record["seed_from"] == "secret"
    assert contexts and not any(leaks(c.encode()) for c in contexts)          # task line and every shown line
    assert sent and not any(leaks(b) for b in sent)                           # stdin, environment, command, profile
    runs = [x for out in results for x in json.loads(out[:out.find(b"\n")])]
    runs = [x for x in runs if x["reports"] != [["ok", 2.0]]]                 # not the sandbox's start-up probe
    assert len(runs) == 9 + 4 and all(x["outcome"] == "ok" for x in runs), runs[:1]   # 9 references, 4 own runs
    first = [dict(x["reports"]) for x in runs if dict(x["reports"])["first"]]
    assert len(first) == 1 + 4                    # the reference batch's first copy, and every session's own run
    for rep in first:
        assert rep["mem"] == 0 and rep["env"] == 0 and rep["files"] == 0, rep
    assert leaks((tmp_path / "log.jsonl").read_bytes())                       # the seed is in the log (kept outside)


def test_coins_an_in_process_program_does_not_reseed_the_callers_numpy_generator():
    from pressure_points.sandbox import InProcess
    np.random.seed(12345)
    expected = np.random.RandomState(12345)
    InProcess().run_batch("pp.report('x', float(np.random.random()))", [np.ones((3, 2))] * 2, ["a", "b"], [{}] * 3,
                          99, 5)
    assert np.random.random() == expected.random()
