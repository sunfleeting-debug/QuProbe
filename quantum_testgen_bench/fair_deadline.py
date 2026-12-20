"""Windows job boundary for a single generation worker. No shell or inherited stdin."""
import ctypes as ct
from ctypes import wintypes as w
import subprocess
import sys
import time

def supervise(argv, seconds, **streams):
    if not 0 < seconds <= 1800 or not argv:
        raise ValueError("invalid generation budget or command")
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    def api(name, *types, result=w.BOOL):
        fn = getattr(kernel, name)
        fn.argtypes, fn.restype = types, result
        def checked(*args):
            value = fn(*args)
            if not value:
                raise ct.WinError(ct.get_last_error())
            return value
        return checked
    create = api("CreateJobObjectW", w.LPVOID, w.LPCWSTR, result=w.HANDLE)
    assign = api("AssignProcessToJobObject", w.HANDLE, w.HANDLE)
    stop = api("TerminateJobObject", w.HANDLE, w.UINT)
    close = api("CloseHandle", w.HANDLE)
    # The worker cannot spawn before assignment, even on a busy host.
    gate = ("import sys,subprocess; "
            "sys.exit(subprocess.call(sys.argv[1:],stdin=subprocess.DEVNULL) "
            "if sys.stdin.buffer.read(1)==b'G' else 125)")
    power = api("SetThreadExecutionState", w.DWORD, result=w.DWORD)
    previous = power(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, no display request
    try:
        job = create(None, None)
    except BaseException:
        power(previous)
        raise
    try:
        start_ns = time.monotonic_ns()
        start = start_ns / 1e9
        deadline = start + seconds
        with subprocess.Popen([sys.executable, "-I", "-S", "-c", gate, *argv],
                              stdin=subprocess.PIPE, **streams) as p:
            try:
                assign(job, int(p._handle))
            except BaseException:
                p.kill()
                raise
            try:
                if time.monotonic() < deadline:
                    p.stdin.write(b"G")
                    p.stdin.flush()
                rc = wait_until(p, deadline)
                elapsed = time.monotonic()-start
                late = rc is None or elapsed >= seconds
                return dict(status="timeout" if late else "failed" if rc else "completed",
                            elapsed=elapsed, returncode=rc, seconds=seconds,
                            start_ns=start_ns, deadline_ns=start_ns+int(seconds*1e9))
            finally:
                stop(job, 124)
                p.wait()
    finally:
        try:
            close(job)
        finally:
            power(previous)

def cleanup_container(name):
    """Only remove a uniquely named trial container. Fail closed on daemon errors."""
    import re
    if not re.fullmatch(r"quprobe-fair-[0-9a-f]{32}", name):
        raise ValueError("invalid trial name")
    def lookup():
        return subprocess.check_output(
            ["docker", "ps", "-aq", "--no-trunc", "--filter", "name=^/"+name+"$"],
            text=True, timeout=45).strip()
    cid = lookup()
    if cid:
        if not re.fullmatch(r"[0-9a-f]{64}", cid):
            raise RuntimeError("ambiguous container")
        subprocess.run(["docker", "rm", "-f", cid], timeout=45, check=False)
    if lookup():
        raise RuntimeError("trial container still present")
    return bool(cid)

def cleanup_swe(trial):
    import re
    if not re.fullmatch("[a-f0-9]{32}", trial):
        raise ValueError("invalid trial")
    def ids():
        return subprocess.check_output(["docker","ps","-aq","--no-trunc","--filter",
            "label=quprobe.swe="+trial],text=True,timeout=45).split()
    found=ids()
    for cid in found:
        if not re.fullmatch("[a-f0-9]{64}", cid):
            raise RuntimeError("bad docker id")
        subprocess.run(["docker","rm","-f",cid],timeout=45,check=False)
    if ids():
        raise RuntimeError("SWE containers remain")
    return bool(found)


def wait_until(process, deadline):
    # Windows process waits exclude standby. Check the monotonic deadline on resume.
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            return process.wait(timeout=min(remaining, 0.25))
        except subprocess.TimeoutExpired:
            continue
