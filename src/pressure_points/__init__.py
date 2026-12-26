"""Pressure Points: an exact test of whether an analysis agent found a real difference in a paired comparison.

    import pressure_points as pp
    table = pp.Table(values, columns, rows)          # per-row differences, B minus A
    result = pp.certify(table, my_agent)             # the real session and 19 relabelled twins
    print(result.summary())

It tests whether anything changed, at an exact level, however the agent explores, provided the agent cannot know
the coins (each call draws a secret seed). It does not certify which finding: the agent's finding is a description.
For questions fixed in advance: pp.compare (two versions), pp.fixed_list (several cells, maxT), and pp.plan (is the
eval big enough). See the README.
"""
import sys as _sys

if _sys.platform.startswith(("win32", "cygwin")):
    raise ImportError("Pressure Points supports Linux and macOS. On Windows, use WSL (Windows Subsystem for Linux).")

from .agent import SYSTEM_PROMPT, Agent, reduce_reply
from .certify import Result, certify
from .config import Config
from .data import Search, Table
from .finding import tstat
from .fixed import Comparison, compare, fixed_list
from .plan import Plan, plan
from .sandbox import SandboxUnavailable
from .store import ReplayDiverged

__version__ = "0.1.1"
__all__ = ["Agent", "Comparison", "Config", "Plan", "ReplayDiverged", "Result", "SYSTEM_PROMPT", "SandboxUnavailable", "Search", "Table",
           "certify", "compare", "fixed_list", "plan", "reduce_reply", "tstat", "__version__"]
