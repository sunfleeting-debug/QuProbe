"""Offline request / result round trips through the restricted CLI adapters."""
import json
import pytest
from cli_protocols import translate, events


def reply(name, reason="tool_calls", arguments='{"command":"echo 1"}'):
    call = dict(type="function", id="call_1", function=dict(name=name, arguments=arguments))
    message = dict(content="运行", tool_calls=[call])
    return json.dumps(dict(choices=[dict(message=message, finish_reason=reason)],
                           usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15)))


def decode(protocol, raw, tools):
    stream = events(protocol, raw, "DeepSeek", tools=tools)
    frames = []
    for frame in stream.decode().strip().split("\n\n"):
        header, data = frame.splitlines()
        obj = json.loads(data.removeprefix("data: "))
        assert header == "event: " + obj["type"]
        frames.append(obj)
    return frames


def test_messages_tool_roundtrip():
    body = dict(system=[dict(type="text", text="local")], stream=True, max_tokens=77,
                messages=[dict(role="user", content="test")],
                tools=[dict(name="Bash", input_schema={"type": "object"}), dict(name="WebSearch")])
    chat = translate("messages", body, "DeepSeek")
    assert chat["max_tokens"] == 77 and chat["stream"] is False
    assert [t["function"]["name"] for t in chat["tools"]] == ["Bash"]
    frames = decode("messages", reply("Bash"), chat["tools"])
    assert frames[0]["message"]["usage"]["input_tokens"] == 10
    assert frames[-2]["usage"]["output_tokens"] == 5
    assert frames[-2]["delta"]["stop_reason"] == "tool_use"
    assert frames[-1]["type"] == "message_stop"
    call = next(f["content_block"] for f in frames if f.get("index") == 1)
    call["input"] = json.loads(next(f["delta"]["partial_json"] for f in frames
                                    if f.get("delta", {}).get("type") == "input_json_delta"))
    assert call["id"] == "call_1" and call["input"] == {"command": "echo 1"}
    body["messages"].extend([dict(role="assistant", content=[call]),
        dict(role="user", content=[dict(type="tool_result", tool_use_id=call["id"],
                                         content=[dict(type="text", text="bad exit")], is_error=True)])])
    history = translate("messages", body, "DeepSeek")["messages"]
    assert history[-2]["tool_calls"][0]["id"] == history[-1]["tool_call_id"] == "call_1"
    assert history[-1]["content"] == "Error: bad exit"


def test_responses_tool_roundtrip():
    body = dict(input=[dict(role="developer", content="local"), dict(role="user", content="test")],
                tools=[dict(type="function", name="exec_command", parameters={"type": "object"}),
                       dict(type="web_search")], stream=True, max_output_tokens=88)
    chat = translate("responses", body, "DeepSeek")
    assert chat["max_tokens"] == 88 and chat["messages"][0]["role"] == "system"
    assert [t["function"]["name"] for t in chat["tools"]] == ["exec_command"]
    frames = decode("responses", reply("exec_command", arguments='{"cmd":"echo 1"}'), chat["tools"])
    assert [e["sequence_number"] for e in frames] == list(range(len(frames)))
    assert frames[0]["response"]["status"] == "in_progress"
    assert frames[-1]["type"] == "response.completed"
    assert frames[-1]["response"]["usage"] == dict(input_tokens=10, output_tokens=5, total_tokens=15)
    output = frames[-1]["response"]["output"]
    assert output[0]["content"][0]["text"] == "运行"
    body["input"].extend(output)
    body["input"].append(dict(type="function_call_output", call_id=output[-1]["call_id"], output="1"))
    history = translate("responses", body, "DeepSeek")["messages"]
    assert history[-2]["tool_calls"][0]["id"] == history[-1]["tool_call_id"] == "call_1"
    assert history[-1]["content"] == "1"


@pytest.mark.parametrize("protocol,name", [("messages","Bash"), ("responses","exec_command")])
def test_truncation_drops_incomplete_tool_and_stops(protocol, name):
    frames = decode(protocol, reply(name, reason="length", arguments="{"), [])
    assert "call_1" not in json.dumps(frames)
    if protocol == "messages":
        assert frames[-2]["delta"]["stop_reason"] == "max_tokens"
    else:
        assert frames[-1]["type"] == "response.incomplete"


@pytest.mark.parametrize("protocol,name", [("messages","Bash"), ("responses","exec_command")])
def test_unavailable_tool_is_rejected(protocol, name):
    with pytest.raises(ValueError, match="unavailable"):
        events(protocol, reply(name), "DeepSeek", tools=[])
    with pytest.raises(ValueError, match="unavailable"):
        events(protocol, reply("WebSearch"), "DeepSeek")
    with pytest.raises(ValueError, match="arguments"):
        events(protocol, reply(name, arguments="[]"), "DeepSeek")
    raw = json.loads(reply(name))
    raw["choices"][0]["message"]["tool_calls"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        events(protocol, json.dumps(raw), "DeepSeek")


@pytest.mark.parametrize("changes", [
    dict(max_output_tokens=0), dict(max_output_tokens=True), dict(tool_choice="required"),
    dict(previous_response_id="abc"), dict(input=[dict(role="user", content=[dict(type="input_image")])]),
    dict(tools=[dict(type="web_search")]), dict(stream=False),
])
def test_reject_unsupported_input(changes):
    with pytest.raises(ValueError):
        translate("responses", {**dict(stream=True, input="hello"), **changes}, "DeepSeek")
