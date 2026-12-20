"""Exercise a synthetic tool round-trip with DSH. No real model or session data."""
import json
from agent_relay import relay
from run_exp1_v3_baselines import run_B6_deepseek_harness
from token_guard import Guard
from smoke_relay import send


def simulate(body):
    fields = {t["function"]["name"]: list(t["function"]["parameters"].get("properties", {}))
              for t in body.get("tools", [])}
    if any(m["role"] == "assistant" for m in body["messages"]):
        history = next(m for m in body["messages"] if m["role"] == "assistant")
        print("Assistant field lengths", {k: len(json.dumps(v)) for k, v in history.items()})
        print("Synthetic marker in", [k for k, v in history.items() if "synthetic_marker" in json.dumps(v)])
        return send(body)
    print("Advertised tools", fields)
    tool = next((t for t in fields if t.lower() in {"read", "read_file", "readfile", "bash", "shell"}), None)
    if not tool:
        return send(body)
    arg = next((k for k in fields[tool] if k in {"path", "filePath", "file_path", "command", "cmd"}), "path")
    value = "cat TASK.md" if arg in {"cmd", "command"} else "TASK.md"
    call = dict(type="function", id="call_a", index=0,
                function=dict(name=tool, arguments=json.dumps({arg:value})))
    base = dict(id="chatcmpl-probe",object="chat.completion.chunk",created=1,model="DeepSeek")
    def frame(delta, stop=None):
        return dict(base, choices=[dict(index=0,delta=delta,finish_reason=stop)])
    frames = [frame({"role":"assistant","content":""}),
              frame({"reasoning_content": "synthetic_marker " * 100}),
              frame({"tool_calls":[call]}), frame({}, "tool_calls"),
              dict(base,choices=[],usage=dict(prompt_tokens=350,completion_tokens=352,total_tokens=702))]
    return ("".join("data: "+json.dumps(x)+"\n\n" for x in frames)+"data: [DONE]\n\n").encode()


if __name__ == "__main__":
    g = Guard(100000, estimator="dsv4_chat_margin_v2")
    with relay(g, "DeepSeek", simulate) as (port, ticket):
        _, meta = run_B6_deepseek_harness("def f(): return 1", "qutip.entropy",
             "quprobe-local/qutip:agents", ticket, timeout_sec=45, relay_port=port, relay_model="DeepSeek")
    print("exit", meta["rc"], "requests", len(g.events))
    assert meta["rc"] == 0 and len(g.events) == 2
    g.audit(1054)
