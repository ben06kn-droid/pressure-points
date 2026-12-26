"""Where agent programs run.

`Sandboxed()` (the default) runs each batch of programs in a fresh Python process under the operating system's
sandbox, with an environment built from nothing, so no API key or other variable is inherited:

- macOS: `sandbox-exec`. No network. File contents can be read only in the Python installation and its packages,
  this package's kernel, a scratch directory, and the few system files the interpreter needs to start
  (`SYSTEM_FILES_MAC`); system libraries load from the operating system's shared cache. Writes only to the scratch
  directory, which is deleted afterwards. No POSIX shared memory or semaphores, no attaching to System V shared
  memory, no system services (mach lookups) and no fork, so a program cannot leave readable state for a later run, or
  write elsewhere through a service such as the preferences daemon. (It can still create a System V segment that
  stays until restart; docs/security.md.)
  File names and sizes (metadata) stay visible.
- Linux: `bubblewrap`. Every namespace unshared, so there is no network. Read-only binds of the system libraries, the
  Python installation and the kernel; nothing else exists in the namespace. A private /tmp, one writable directory,
  and the process dies with its parent.
- `user=`: also run as another local account through `sudo -n -u`, a second layer.
- Anywhere else, or when the sandbox cannot start, `Sandboxed` refuses: agent code is not run unsandboxed by default.

This is a safeguard, not a security boundary: a kernel exploit, or a side channel it does not cover, is out of scope.
Run agents you do not trust in a container or a virtual machine.

`Sandboxed()` starts a test program in the sandbox when it is made, and raises `SandboxUnavailable` if that fails, so
a sandbox that cannot run Python fails loudly instead of returning errors for every program.

`InProcess()` runs programs in this process, in a fresh namespace. Use it only for code you wrote yourself, such as
the scripted analysts.

The J reference copies of one look run in one process, each in a fresh namespace; they only ever see relabelled
copies of the canonical form. A session's own run is always its own process.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import kernel as K

KERNEL = Path(K.__file__).resolve()
SYSTEM_FILES_MAC = ("/usr/lib/libffi-trampolines.dylib",     # numpy's ctypes needs it; without it Python aborts
                    "/dev/null")                              # the kernel's stdin and moved stdout
SYSTEM_READ_LINUX = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/ld.so.conf",
                     "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/localtime")
PINNED_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
GRACE_S = 15.0


class SandboxUnavailable(RuntimeError):
    pass


def _real(p) -> str:
    return os.path.realpath(str(p))


def bwrap() -> str:
    return shutil.which("bwrap") or "/usr/bin/bwrap"


def python_roots() -> tuple:
    """The interpreter's installation and the virtual environment (real paths)."""
    return tuple(sorted({_real(sys.base_prefix), _real(sys.prefix), _real(Path(sys.executable).parent)}))


def code_read() -> tuple:
    return (_real(KERNEL.parent),)


def environment(work) -> dict:
    """The sandboxed process's whole environment: nothing is inherited."""
    env = {"PATH": "/usr/bin:/bin", "HOME": _real(work), "TMPDIR": _real(Path(work) / "tmp"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "LANG": "C.UTF-8"}
    env.update(PINNED_ENV)
    return env


def profile(work, read=()) -> str:
    """The macOS sandbox-exec profile."""
    allow = [*python_roots(), *read, _real(work)]
    paths = " ".join(f'(subpath "{p}")' for p in allow)
    files = " ".join(f'(literal "{f}")' for f in SYSTEM_FILES_MAC)
    w = _real(work)
    return "\n".join([
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny ipc-posix* ipc-sysv*)",                # no shared memory or semaphores left behind for a later run
        "(deny mach-lookup)",                         # no system services (cfprefsd would write outside the sandbox)
        "(deny process-fork)",                        # no child process that outlives the run and holds state
        "(deny file-read-data)",
        '(allow file-read-data (literal "/"))',
        f"(allow file-read-data {paths} {files})",
        "(deny file-write*)",
        f'(allow file-write* (subpath "{w}") (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))',
    ])


def bwrap_args(work, read=()) -> list:
    """The bubblewrap command line (Linux)."""
    w = _real(work)
    a = [bwrap(), "--unshare-all", "--die-with-parent", "--new-session", "--hostname", "sandbox", "--proc", "/proc",
         "--dev", "/dev", "--tmpfs", "/tmp"]
    for p in SYSTEM_READ_LINUX:
        a += ["--ro-bind-try", p, p]
    for p in sorted(set(python_roots()) | {_real(x) for x in read}):
        a += ["--ro-bind", p, p]
    for p in (sys.prefix, str(Path(sys.executable).parent)):    # a venv reached through a symlink: its own path too
        if os.path.abspath(p) != _real(p):
            a += ["--ro-bind", _real(p), os.path.abspath(p)]
    return a + ["--bind", w, w, "--chdir", w]


def in_container() -> bool:
    """A best guess that this process already runs inside a container."""
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    try:
        return any(w in open("/proc/1/cgroup").read() for w in ("docker", "containerd", "kubepods", "lxc"))
    except OSError:
        return False


def diagnose() -> str | None:
    """None if an operating-system sandbox starts here; otherwise why not, in plain words."""
    if sys.platform == "darwin":
        return None if os.path.exists("/usr/bin/sandbox-exec") else "macOS's sandbox-exec is missing."
    if not sys.platform.startswith("linux"):
        return f"no sandbox is built for {sys.platform}."
    if not os.path.exists(bwrap()):
        return "bubblewrap (bwrap) is not installed."
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([*bwrap_args(d), "/bin/true"], capture_output=True)
    if p.returncode != 0:
        err = p.stderr.decode(errors="replace").strip().splitlines()
        return f"bubblewrap is installed but cannot start a sandbox ({err[-1] if err else 'exit ' + str(p.returncode)})."
    return None


def available() -> bool:
    """An operating-system sandbox works here."""
    return diagnose() is None


def help_text(problem: str) -> str:
    """What SandboxUnavailable says: the problem, then the three ways forward."""
    lines = [f"No sandbox for the agent's programs: {problem}", "", "Do one of these:"]
    if sys.platform.startswith("linux"):
        lines += [
            "  1. Install bubblewrap: sudo apt install bubblewrap (Debian, Ubuntu), sudo dnf install bubblewrap "
            "(Fedora), or your distribution's package.",
            "  2. If it is installed but cannot start, your system blocks the unprivileged user namespaces it needs "
            "(Ubuntu 23.10 and later do by default). An administrator can allow them, for example with "
            "sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0, which loosens a system-wide protection.",
        ]
    else:
        lines += ["  1. Run on macOS (sandbox-exec ships with it) or on Linux with bubblewrap. On Windows, use WSL."]
    lines += [
        f"  {len(lines) - 2}. If you already run inside a container or virtual machine that you treat as the boundary, pass "
        "unsafe_in_process=True to certify. The agent's programs then run inside this Python process with no "
        "sandbox of their own: they can read and do anything this process can."
        + (" (This process looks like it runs in a container.)" if in_container() else ""),
    ]
    return "\n".join(lines)


def command(argv: list, work, read=(), user: str | None = None) -> list:
    if sys.platform == "darwin":
        cmd = ["/usr/bin/sandbox-exec", "-p", profile(work, read), *argv]
    elif sys.platform.startswith("linux"):
        if not os.path.exists(bwrap()):
            raise SandboxUnavailable(help_text("bubblewrap (bwrap) is not installed."))
        cmd = [*bwrap_args(work, read), *argv]
    else:
        raise SandboxUnavailable(help_text(f"no sandbox is built for {sys.platform}."))
    if user:
        cmd = ["/usr/bin/sudo", "-n", "-u", user, *cmd]
    return cmd


def kernel_argv() -> list:
    return [sys.executable, "-s", "-B", "-P", str(KERNEL)]


def _empty(outcome: str) -> dict:
    return {"outcome": outcome, "stdout": "", "stderr": "", "reports": []}


class Sandboxed:
    name = "sandbox"

    def __init__(self, user: str | None = None, work_base=None):
        problem = diagnose()
        if problem:
            raise SandboxUnavailable(help_text(problem))
        self.user = user
        self.base = Path(work_base) if work_base else None
        self.processes = 0
        probe = "pp.report('ok', float(np.ones(2).sum()))"
        r = self.run_batch(probe, [np.ones((1, 1))], ["a"], [{}], 0, 30, _probe=True)[0]
        if r["outcome"] != "ok" or r["reports"] != [["ok", 2.0]]:
            raise SandboxUnavailable(help_text(
                f"the sandbox started but could not run Python ({r['outcome']}): {r.get('stderr', '')[-300:].strip()}"))

    def run_batch(self, source: str, arrays: list, columns: list, rows: list, seed: int, timeout: float,
                  _probe: bool = False, first_timeout_stops: bool = False) -> list:
        stack = np.stack([np.asarray(a, dtype=float) for a in arrays])
        b = io.BytesIO()
        np.save(b, stack, allow_pickle=False)
        head = {"source": source, "seed": int(seed), "timeout": timeout, "columns": columns, "rows": rows,
                "first_timeout_stops": first_timeout_stops}
        stdin = json.dumps(head).encode() + b"\n" + b.getvalue()
        work = Path(tempfile.mkdtemp(prefix="pp-", dir=self.base))
        (work / "tmp").mkdir()
        if self.user:
            os.chmod(work, 0o777)
            os.chmod(work / "tmp", 0o777)
        self.processes += 0 if _probe else 1
        try:
            p = subprocess.run(command(kernel_argv(), work, code_read(), self.user), input=stdin, capture_output=True,
                               env=environment(work), cwd=str(work),
                               timeout=(timeout or 0) * len(arrays) + GRACE_S)
        except subprocess.TimeoutExpired:
            return [_empty("timeout") for _ in arrays]
        finally:
            shutil.rmtree(work, ignore_errors=True)
        nl = p.stdout.find(b"\n")
        if p.returncode != 0 or nl < 0:
            err = {"outcome": "error:KernelExited", "stdout": "", "reports": [],
                   "stderr": p.stderr.decode(errors="replace")[-500:] if _probe else ""}
            return [dict(err) for _ in arrays]
        res = json.loads(p.stdout[:nl])
        return res if isinstance(res, list) and len(res) == len(arrays) else [_empty("error:KernelExited")
                                                                               for _ in arrays]


class InProcess:
    """Runs programs in this process. Only for code you trust."""
    name = "inprocess"

    def run_batch(self, source: str, arrays: list, columns: list, rows: list, seed: int, timeout: float,
                  first_timeout_stops: bool = False) -> list:
        # A program seeds numpy's global generator with pp.seed (a function of its text). Restore the caller's state,
        # so the agent cannot set the generator a user's `run` may draw from.
        state = np.random.get_state()
        try:
            return K.run_stack(source, arrays, columns, rows, seed, timeout, K.compiled(source), first_timeout_stops)
        finally:
            np.random.set_state(state)
