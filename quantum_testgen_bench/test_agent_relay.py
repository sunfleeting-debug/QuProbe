import json
from concurrent.futures import ThreadPoolExecutor
import requests
import pytest
from agent_relay import relay, usage_for
from token_guard import Guard, AccountingError
from smoke_relay import send

def test_b6_reservation_miss(tmp_path):
    journal = tmp_path / "relay.json"
    guard = Guard(100000, 68845)
    body = dict(model="DeepSeek", messages=[dict(role="user", content="x")], max_tokens=32768)
    request_usage = {}
    def upstream(req):
        reserve = guard.pending[0]
        prompt = reserve + 193
        completion = 2003
        request_usage.update(reserve=reserve, prompt=prompt)
        return json.dumps({"usage":{"prompt_tokens":prompt,"completion_tokens":completion,
                                    "total_tokens":prompt+completion}}).encode()
    with pytest.raises(AccountingError, match="prompt_reserve_exceeded"):
        with relay(guard, "DeepSeek", upstream, journal=journal) as (port, ticket):
            for status in (502, 503):
                assert requests.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                    headers={"Authorization":"Bearer "+ticket}, timeout=5, json=body).status_code == status
    report = json.loads(journal.read_text(encoding="utf-8"))
    assert report["charged"] == 68845
    assert report["observed_total"] == 68845 + request_usage["prompt"] + 2003
    assert request_usage["prompt"] == request_usage["reserve"] + 193
    assert report["violations"] == ["prompt_reserve_exceeded"]
    with pytest.raises(AccountingError):
        guard.audit(68845)

@pytest.mark.parametrize("usage,total,reason", [
    (None, None, "missing_or_invalid_usage"),
    (dict(prompt_tokens=5,completion_tokens=1,total_tokens=7), None, "inconsistent_usage"),
    (dict(prompt_tokens=1000,completion_tokens=1,total_tokens=1001), 1001, "budget_exceeded"),
])
def test_failed_observation(usage,total,reason):
    guard = Guard(1000)
    assert guard.admit(dict(messages=[],max_tokens=10))
    with pytest.raises(AccountingError):
        guard.settle(usage)
    assert reason in guard.violations
    assert guard.observed_total == total and guard.used == 0

def test_concurrent():
    guard = Guard(600)
    with relay(guard, "DeepSeek", send) as (port, ticket):
        def request(key):
            return requests.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                headers={"Authorization":"Bearer "+key}, timeout=5,
                json={"model":"DeepSeek","messages":[{"role":"user","content":"hi"}],
                      "stream":True,"max_tokens":200}).status_code
        assert request("invalid") == 401
        with ThreadPoolExecutor(2) as pool:
            assert sorted(pool.map(request,[ticket,ticket])) == [200,402]
    assert guard.audit(352)["stopped"]

def test_incomplete_stream():
    with pytest.raises(AccountingError):
        usage_for(b'data: {"usage":{}}', True)

def test_tools_reserved():
    g=Guard(1000)
    assert not g.admit(dict(messages=[],tools=[{"description":"x"*1200}],max_tokens=1))


def test_latest_syntax_valid_snapshot_not_best_score(tmp_path):
    from agent_relay import SuiteSnapshots
    snapshots = SuiteSnapshots()
    snapshots.workspace = tmp_path
    target = tmp_path / "test_generated.py"
    target.write_text("def test_a(): assert True")
    snapshots.capture()
    target.write_text("def test_b(): assert False")
    snapshots.capture()
    target.write_text("def test_b(): assert")
    snapshots.capture()
    target.unlink()
    snapshots.capture()
    assert snapshots.latest == "def test_b(): assert False"
    assert len(snapshots.records) == 2


def test_checkpoint_before_blocked_call(tmp_path):
    from agent_relay import SuiteSnapshots
    snapshots = SuiteSnapshots()
    snapshots.workspace = tmp_path
    guard = Guard(100)
    with relay(guard, "DeepSeek", lambda _: pytest.fail("unexpected request"), snapshots) as (port, ticket):
        (tmp_path / "test_generated.py").write_text("def test_x(): pass")
        r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                          headers={"Authorization":"Bearer " + ticket}, timeout=5,
                          json={"model":"DeepSeek","messages":[{"role":"user","content":"hi"}]})
        assert r.status_code == 402
    assert snapshots.latest == "def test_x(): pass"
    assert guard.used == 0


def request_for(protocol):
    body = dict(model="local-client", stream=True)
    user = dict(role="user", content="Write one test")
    if protocol == "messages":
        body.update(messages=[user], max_tokens=50000, tools=[
            dict(name="Bash", input_schema=dict(type="object")),
            dict(name="Other", input_schema=dict(type="object"))])
    else:
        body.update(input=[user], max_output_tokens=50000, tools=[
            dict(type="function", name="exec_command", parameters=dict(type="object")),
            dict(type="function", name="Other", parameters=dict(type="object"))])
    return body


def post(port, key, protocol, body):
    path = "messages?beta=true" if protocol == "messages" else protocol
    headers = {"x-api-key": key} if protocol == "messages" else {"Authorization": "Bearer " + key}
    with requests.Session() as session:
        session.trust_env = False
        return session.post(f"http://127.0.0.1:{port}/v1/{path}", json=body, headers=headers, timeout=4)


@pytest.mark.parametrize("protocol,tool", [("messages", "Bash"), ("responses", "exec_command")])
def test_cli_tool_roundtrip(tmp_path, protocol, tool):
    journal = tmp_path / "relay.json"
    guard = Guard(6000)
    client = request_for(protocol)
    calls = []

    def upstream(body):
        calls.append(body)
        assert body["model"] == "DeepSeek"
        assert body["stream"] is False and 0 < body["max_tokens"] < 6000
        assert [t["function"]["name"] for t in body["tools"]] == [tool]
        if len(calls) == 1:
            function = dict(name=tool, arguments='{"cmd":"pwd"}')
            message = dict(role="assistant", content=None, tool_calls=[
                dict(type="function", id="call_xyz", function=function)])
            reason = "tool_calls"
        else:
            assert body["messages"][-1] == dict(role="tool", tool_call_id="call_xyz", content="done")
            message, reason = dict(role="assistant", content="Finished"), "stop"
        return json.dumps(dict(choices=[dict(message=message, finish_reason=reason)],
                               usage=dict(prompt_tokens=110, completion_tokens=23, total_tokens=133))).encode()

    with relay(guard, "DeepSeek", upstream, journal=journal, protocol=protocol) as (port, key):
        assert post(port, "bad", protocol, client).status_code == 401
        assert post(port, key, "chat/completions", client).status_code == 404
        assert post(port, key, protocol, dict(client, stream=False)).status_code == 400
        first = post(port, key, protocol, client)
        assert first.status_code == 200 and first.headers["Content-Type"] == "text/event-stream"
        assert "call_xyz" in first.text
        if protocol == "messages":
            client["messages"].extend([
                dict(role="assistant", content=[dict(type="tool_use", id="call_xyz", name=tool, input={"cmd":"pwd"})]),
                dict(role="user", content=[dict(type="tool_result", tool_use_id="call_xyz", content="done")])])
        else:
            client["input"].extend([
                dict(type="function_call", call_id="call_xyz", name=tool, arguments='{"cmd":"pwd"}'),
                dict(type="function_call_output", call_id="call_xyz", output="done")])
        second = post(port, key, protocol, client)
        assert second.status_code == 200 and "Finished" in second.text
    assert len(calls) == 2 and guard.audit(266)["observed_total"] == 266
    report = json.loads(journal.read_text(encoding="utf-8"))
    assert report["protocol"] == protocol and report["adapted"]
    assert report["translations"][0]["forwarded_tools"] == [tool]
    assert report["translations"][0]["omitted_tools"] == ["Other"]
    assert "Write one test" not in str(report) and key not in str(report)


def test_no_retry_when_response_translation_fails(tmp_path):
    guard, journal = Guard(6000), tmp_path / "relay.json"
    def upstream(body):
        return b'{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":8,"total_tokens":108}}'
    with pytest.raises(AccountingError):
        with relay(guard, "DeepSeek", upstream, journal=journal, protocol="responses") as (port, key):
            for status in [502, 503]:
                assert post(port, key, "responses", request_for("responses")).status_code == status
    report = json.loads(journal.read_text(encoding="utf-8"))
    assert report["stage"] == "translation_error"
    assert report["charged"] == report["observed_total"] == 108


def test_no_spend_on_insufficient_budget():
    guard = Guard(30)
    with relay(guard, "DeepSeek", lambda _: pytest.fail(), protocol="messages") as (port, key):
        assert post(port, key, "messages", request_for("messages")).status_code == 402
    assert guard.audit(0)["stopped"]
