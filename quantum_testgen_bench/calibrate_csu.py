"""Small, synthetic calibration set for the CSU DeepSeek alias. Offline by default."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from deepseek_meter import REV, estimate, history_tokens


def cases():
    tools = [dict(type="function", function=dict(name="record", description="Record a text sample.",
             parameters=dict(type="object", properties={"sample": {"type": "string"}}, required=["sample"])))]
    start = [dict(role="user", content="Reply OK after recording the sample. Do not call more tools.")]
    yield "plain", dict(messages=start)
    for name, n, history in [("short", 1, 0), ("history", 1, 120), ("code", 140, 0), ("mixed", 140, 120)]:
        sample = "".join(f"def value_{i}(a):\n    return a + {i}\n" for i in range(n))
        call = dict(type="function", id="call_1", function=dict(name="record",
                    arguments=json.dumps(dict(sample=sample))))
        assistant = dict(role="assistant", content="", tool_calls=[call])
        if history:
            assistant["reasoning_content"] = "synthetic calibration sample. " * history
        result = dict(role="tool", tool_call_id="call_1", content="Done.")
        yield name, dict(messages=[*start, assistant, result], tools=tools)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, help="create a fresh JSONL report and query CSU")
    path = parser.parse_args().live
    rows = []
    for name, case in cases():
        body = dict(model="DeepSeek", max_tokens=8, **case)
        row = dict(case=name, estimate=estimate(body), history=history_tokens(body), revision=REV,
                   request_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())
        rows.append((row, body))
    if path is None:
        for row, _ in rows:
            print(row["case"], row["estimate"], row["history"])
        return
    from agent_relay import provider
    from run_phase3_baselines import load_env
    env = load_env(Path(__file__).with_name(".env"))
    send = provider("https://api.chat.csu.edu.cn/v1", env["OPENAI_API_KEY"])
    with path.open("x", encoding="utf-8") as out:
        for row, body in rows:
            try:
                result = json.loads(send(body))
                usage = result["usage"]
                model = result.get("model", "")
                row["returned_model"] = model if re.fullmatch(r"[A-Za-z0-9_./-]{1,100}", model) else "unknown"
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if type(usage.get(k)) is not int or usage[k] < 0:
                        raise ValueError("invalid usage")
                    row[k] = usage[k]
                if row["prompt_tokens"] + row["completion_tokens"] != row["total_tokens"]:
                    raise ValueError("inconsistent usage")
                row["delta"] = row["prompt_tokens"] - row["estimate"]
            except Exception as exc:
                row["error"] = str(exc) if re.fullmatch("upstream HTTP [0-9]{3}", str(exc)) else type(exc).__name__
                raise SystemExit("Calibration stopped at " + row["case"] + " " + row["error"]) from None
            finally:
                print(json.dumps(row), file=out, flush=True)
            print(row["case"], row["estimate"], row["history"], row["prompt_tokens"], row["delta"],
                  row["total_tokens"], row["returned_model"], flush=True)


if __name__ == "__main__":
    main()
