"""The default sandbox refuses reads outside its allow-list, network and writes outside its scratch directory, and
inherits no environment. On macOS and Linux these tests fail, not skip, when the sandbox does not work: a missing
sandbox must be loud. Elsewhere they are skipped."""
import os
import sys

import numpy as np
import pytest

import pressure_points as pp
from pressure_points import sandbox as S
from pressure_points.scripted import Greedy

SUPPORTED = sys.platform == "darwin" or sys.platform.startswith("linux")
pytestmark = pytest.mark.skipif(not SUPPORTED, reason=f"no sandbox is built for {sys.platform}")


def test_the_sandbox_works_on_this_platform():
    assert S.available(), "no working sandbox (macOS sandbox-exec, or Linux bubblewrap: apt install bubblewrap)"
    S.Sandboxed()          # raises SandboxUnavailable if Python cannot run inside it


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS read list")
def test_system_files_are_not_readable():
    for f in ("/etc/hosts", "/private/etc/passwd", "/Library/Preferences/.GlobalPreferences.plist",
              "/System/Library/CoreServices/SystemVersion.plist", "/usr/share/zoneinfo/UTC"):
        if os.path.exists(f):
            r = one(f"open({f!r}, 'rb').read(1); pp.report('read', 1)")
            assert r["outcome"].startswith("error:") and r["reports"] == [], f


def one(src, tmp=None):
    return S.Sandboxed().run_batch(src, [np.ones((3, 2))], ["a", "b"], [{}] * 3, 0, 10)[0]


def test_matches_in_process():
    src = "X = pp.data(); pp.report('m', float(X.mean())); print('hi')"
    a = S.Sandboxed().run_batch(src, [np.ones((3, 2)), 2 * np.ones((3, 2))], ["a", "b"], [{}] * 3, 0, 10)
    b = S.InProcess().run_batch(src, [np.ones((3, 2)), 2 * np.ones((3, 2))], ["a", "b"], [{}] * 3, 0, 10)
    assert a == b


def test_refuses_reads_outside_the_allow_list(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    r = one(f"open({str(secret)!r}).read(); pp.report('read', 1)")
    assert r["outcome"].startswith("error:") and r["reports"] == []
    home = os.path.expanduser("~")
    assert one(f"import os; os.listdir({home!r}); pp.report('ls', 1)")["outcome"].startswith("error:")


def test_refuses_network():
    r = one("import socket; socket.create_connection(('1.1.1.1', 80), timeout=3); pp.report('net', 1)")
    assert r["outcome"].startswith("error:")


def test_refuses_writes_outside_its_directory(tmp_path):
    target = tmp_path / "out.txt"
    r = one(f"open({str(target)!r}, 'w').write('x'); pp.report('w', 1)")
    assert r["outcome"].startswith("error:") and not target.exists()
    assert one("open('f', 'w').write('x'); pp.report('w', open('f').read())")["reports"] == [["w", "x"]]


def test_inherits_no_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-key")
    r = one("import os; pp.report('k', 'ANTHROPIC_API_KEY' in os.environ); pp.report('n', len(os.environ))")
    assert r["reports"][0] == ["k", False] and r["reports"][1][1] < 20


def test_a_whole_certificate_in_the_sandbox_matches_in_process(table):
    a = pp.certify(table, Greedy(), copies=19, twins=4, seed=3)
    b = pp.certify(table, Greedy(), copies=19, twins=4, unsafe_in_process=True, seed=3)
    ra, rb = a.record, b.record
    ra.pop("executor"), rb.pop("executor")
    assert ra == rb


def test_an_unavailable_sandbox_says_what_to_do(monkeypatch):
    monkeypatch.setattr(S.sys, "platform", "linux")
    monkeypatch.setattr(S, "bwrap", lambda: "/nonexistent/bwrap")
    msg = S.help_text(S.diagnose())
    assert "bubblewrap (bwrap) is not installed" in msg
    for words in ("sudo apt install bubblewrap", "apparmor_restrict_unprivileged_userns", "unsafe_in_process=True"):
        assert words in msg
    with pytest.raises(S.SandboxUnavailable, match="Do one of these"):
        S.Sandboxed()


def test_a_timeout_alarm_that_fires_after_the_program_has_ended_is_not_raised_out_of_the_kernel(monkeypatch):
    """Found on a slow CI runner (25 Dec): the alarm repeats every 0.05 s until cancelled, and one repeat landed in the
    kernel's own error handling, after the program had ended, so the kernel's timeout escaped certify. Here the
    program catches the first alarm and raises; the kernel's handling is slowed so the next alarm lands in it."""
    import time as _time
    from pressure_points import kernel as K
    real = K.traceback.format_exception_only

    def slow(*a, **kw):
        _time.sleep(0.3)
        return real(*a, **kw)
    monkeypatch.setattr(K.traceback, "format_exception_only", slow)
    src = "try:\n    while True:\n        pass\nexcept BaseException:\n    raise ValueError('caught it')\n"
    r = K.execute(src, np.ones((3, 1)), ["a"], [{}] * 3, 1, timeout=0.1)
    assert r["outcome"] == "timeout" and r["reports"] == []


def test_a_program_cannot_leave_shared_memory_for_a_later_run():
    """Second audit round: state kept across certify calls on the same data would pick out the real session. On
    macOS the profile denies POSIX shared memory; on Linux each run has its own IPC namespace."""
    import uuid
    from pressure_points.sandbox import Sandboxed
    name = "/pp" + uuid.uuid4().hex[:12]
    write = (f"import _posixshmem, mmap, os\ntry:\n    fd = _posixshmem.shm_open('{name}', os.O_CREAT | os.O_RDWR, 0o600)\n"
             "    os.ftruncate(fd, 16)\n    m = mmap.mmap(fd, 16)\n    m[0] = 42\nexcept OSError:\n    pass\n")
    read = (f"import _posixshmem, mmap, os\ntry:\n    fd = _posixshmem.shm_open('{name}', os.O_RDWR, 0o600)\n"
            "    pp.report('val', int(mmap.mmap(fd, 16)[0]))\nexcept OSError as e:\n    pp.report('err', e.errno)\n")
    ex = Sandboxed()
    try:
        ex.run_batch(write, [np.ones((2, 1))], ["a"], [{}, {}], 0, 10)
        r = ex.run_batch(read, [np.ones((2, 1))], ["a"], [{}, {}], 0, 10)[0]
        assert r["reports"] and r["reports"][0][0] == "err", r
    finally:
        try:
            import _posixshmem
            _posixshmem.shm_unlink(name)
        except OSError:
            pass


@pytest.mark.skipif(sys.platform != "darwin", reason="the preferences daemon is macOS's")
def test_a_program_cannot_write_preferences_through_the_system_service():
    import subprocess
    import uuid
    from pressure_points.sandbox import Sandboxed
    domain = "pp.probe." + uuid.uuid4().hex[:8]
    src = ("import ctypes\ncf = ctypes.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')\n"
           "cf.CFStringCreateWithCString.restype = ctypes.c_void_p\n"
           "cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]\n"
           "s = lambda x: cf.CFStringCreateWithCString(None, x.encode(), 0x08000100)\n"
           "cf.CFPreferencesSetAppValue.argtypes = [ctypes.c_void_p] * 3\n"
           "cf.CFPreferencesAppSynchronize.argtypes = [ctypes.c_void_p]\n"
           f"cf.CFPreferencesSetAppValue(s('k'), s('v'), s('{domain}'))\n"
           f"pp.report('sync', bool(cf.CFPreferencesAppSynchronize(s('{domain}'))))\n")
    try:
        r = Sandboxed().run_batch(src, [np.ones((2, 1))], ["a"], [{}, {}], 0, 10)[0]
        assert r["reports"] == [["sync", False]], r
        assert subprocess.run(["defaults", "read", domain], capture_output=True).returncode != 0
    finally:
        subprocess.run(["defaults", "delete", domain], capture_output=True)
