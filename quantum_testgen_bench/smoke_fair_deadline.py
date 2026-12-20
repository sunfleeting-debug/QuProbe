"""Offline Docker timeout smoke, run explicitly."""
from fair_deadline import cleanup_container, supervise
import uuid

if __name__ == "__main__":
    name = "quprobe-fair-" + uuid.uuid4().hex
    try:
        result = supervise(["docker", "run", "--pull=never", "--network=none",
                            "--name", name, "--entrypoint", "python",
                            "quprobe-local/qutip-plot:agents", "-c",
                            "import time; print('ready',flush=True); time.sleep(90)"], 20)
        print(result)
    finally:
        removed = cleanup_container(name)
        print("removed", removed)
    assert result["status"] == "timeout" and removed
