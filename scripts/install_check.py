"""Build the wheel, install it with no extras into a fresh environment, and use every public function once.

    python scripts/install_check.py            # from a clone (about a minute; downloads numpy and scipy)

This is what `pip install pressure-points` gives a user: only the core dependencies, the package files the wheel
carries (the system prompt included), and nothing from this source tree. The check runs outside the clone, in
isolated mode, so an import cannot fall back on the source files. It fails if the build, the install, an import or
any call fails, or if an extra's package (pandas, anthropic) turns out to be installed.
"""
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SMOKE = r'''
import importlib.util, json
import numpy as np
import pressure_points as pp
from pressure_points.scripted import Greedy, HillClimber
from pressure_points.models import anthropic as client      # imports without the anthropic extra

for extra in ("pandas", "anthropic"):
    assert importlib.util.find_spec(extra) is None, f"{extra} is installed: not a plain install"
assert pp.__version__ == VERSION, pp.__version__
assert len(pp.SYSTEM_PROMPT) > 200, "the system prompt is missing"
rng = np.random.default_rng(0)
a, b = rng.random(30), rng.random(30) + 0.2
print("compare", pp.compare(a, b))
print("plan, sd", pp.plan(40, sd=1.0).smallest_gain)
print("plan, disagreement", pp.plan(40, disagreement=0.3).smallest_gain)
print("fixed_list", sorted(pp.fixed_list({"x": b - a, "y": a - b}, copies=199)))
print("tstat", pp.tstat(b - a))
print("reduce_reply", pp.reduce_reply('<think>x</think> {"action": "decline"}'))
rows = [{"group": i % 3} for i in range(60)]
table = pp.Table(rng.standard_normal((60, 3)), ["m1", "m2", "m3"], rows, description="a plain-install check")
r = pp.certify(table, Greedy(), seed=1, unsafe_in_process=True)
print("certify, table", r.p, isinstance(r, pp.Result))
pr = rng.beta(2, 4, size=40)
search = pp.Search(lambda s, e: float(rng.random() < pr[e]), examples=list(range(40)), baseline={"variant": 0},
                   rows=[{"group": i // 10} for i in range(40)], description="a plain-install check")
r = pp.certify(search, HillClimber(n=4), seed=1, unsafe_in_process=True)
print("certify, search", r.p)
print("Config", pp.Config.__name__, "Agent", pp.Agent.__name__, "errors", pp.ReplayDiverged.__name__,
      pp.SandboxUnavailable.__name__, "client", client.__name__)
print("PLAIN INSTALL OK")
'''


def run(args, **kw):
    print("$", " ".join(str(a) if len(str(a)) < 100 else "<the check script>" for a in args), flush=True)
    return subprocess.run(args, check=True, **kw)


def main() -> int:
    version = next(l.split('"')[1] for l in (ROOT / "pyproject.toml").read_text().splitlines()
                   if l.startswith("version ="))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            run([sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps", "-q", "-w", str(tmp / "dist")])
            wheel = next((tmp / "dist").glob("pressure_points-*.whl"))
            venv.create(tmp / "env", with_pip=True)
            py = tmp / "env" / ("Scripts" if sys.platform == "win32" else "bin") / "python"
            run([str(py), "-m", "pip", "install", "-q", str(wheel)])
            run([str(py), "-I", "-c", SMOKE.replace("VERSION", repr(version))], cwd=tmp)
        except subprocess.CalledProcessError as e:
            print(f"install check: FAILED ({' '.join(str(a) for a in e.cmd[:3])} exited {e.returncode})")
            return 1
    print(f"install check: the {version} wheel, installed with no extras, imports and runs every public function")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
