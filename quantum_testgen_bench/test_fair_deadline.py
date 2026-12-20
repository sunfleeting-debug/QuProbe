import sys
import time
import pytest
from fair_deadline import supervise

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")

def run(code, seconds=5):
    return supervise([sys.executable, "-c", code], seconds)

def test_exit():
    assert run("pass")["status"] == "completed"
    assert run("raise SystemExit(17)")["returncode"] == 17

@pytest.mark.parametrize("wait", [False, True])
def test_late_grandchild(tmp_path, wait):
    marker = tmp_path / "marker"
    late = tmp_path / "late"
    child = (f"import time,pathlib; pathlib.Path({str(marker)!r}).touch(); "
             f"time.sleep(1.6); pathlib.Path({str(late)!r}).touch()")
    code = (f"import subprocess,sys,time,pathlib; p=subprocess.Popen([sys.executable,'-c',{child!r}]); "
            f"path=pathlib.Path({str(marker)!r})\nwhile not path.exists(): time.sleep(.01)\n"
            + ("p.wait()" if wait else ""))
    result = run(code, 1)
    assert marker.exists()
    assert result["status"] == ("timeout" if wait else "completed")
    time.sleep(1.8)
    assert not late.exists()

def test_bounds():
    for seconds in [0, -1, 1801, float('nan')]:
        with pytest.raises(ValueError):
            run("pass", seconds)

def test_resume_after_deadline(monkeypatch):
    import fair_deadline as fd
    clock=iter([10.0,4500.0])
    monkeypatch.setattr(fd.time,"monotonic",lambda:next(clock))
    class Sleeping:
        def wait(self,timeout):
            assert timeout<=0.25
            raise fd.subprocess.TimeoutExpired("worker",timeout)
    assert fd.wait_until(Sleeping(),175.0) is None
