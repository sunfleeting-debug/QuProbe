"""Exercise SWE-agent against a mock tool-calling upstream without a model key."""
import json
from run_exp1_v3_baselines import run_B5_swe_agent
from agent_relay import relay, SuiteSnapshots
from token_guard import Guard


def send(body):
    assert "submit" in [tool["function"]["name"] for tool in body["tools"]]
    if guard.events:
        observation = body["messages"][-1]["content"]
        print(observation[-900:],flush=True)
        assert "1 passed" in observation
        assert "def test_demo" in snapshots.latest, "expected a pre-submit container snapshot"
    call = dict(id="call_submit", type="function", function=dict(name="submit", arguments="{}"))
    if not guard.events:
        args = {"command": "pwd; which python; python -V; echo 'def test_demo(): import qutip; assert qutip.basis(2,0).shape == (2,1)' > test_generated.py; python -m pytest -q test_generated.py"}
        call = dict(id="call_edit", type="function", function=dict(name="bash", arguments=json.dumps(args)))
    message = dict(role="assistant", content="Submitting.", tool_calls=[call])
    return json.dumps(dict(id="chatcmpl-test", object="chat.completion", model="DeepSeek", created=1,
        choices=[dict(index=0, message=message, finish_reason="tool_calls")],
        usage=dict(prompt_tokens=350, completion_tokens=2, total_tokens=352))).encode()


if __name__ == "__main__":
    guard = Guard(35000)
    snapshots = SuiteSnapshots()
    with relay(guard, "DeepSeek", send, snapshots) as (port, key):
        code, meta = run_B5_swe_agent("def f(): return 1", "qutip.entropy", "quprobe-local/qutip:swe",
                                   f"http://127.0.0.1:{port}/v1", key, "DeepSeek",
                                   timeout_sec=120, snapshots=snapshots)
    print(meta["rc"], meta["timed_out"], meta.get("exit_status"), guard.used)
    assert meta["rc"] == 0 and not meta["timed_out"]
    assert "def test_demo" in code
    assert snapshots.latest == code
    guard.audit(704)
