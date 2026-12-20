"""Offline B7/B8 smoke test. Run 'python smoke_cli_relay.py' from the bench directory.

The scripted model instructs real CLI tools to write a fixed test, then checks
their tool results. This measures protocol compatibility, not generation quality.
Only the isolated Docker container runs the clients, relay, and test suite.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


IMAGE = "quprobe-local/qutip:agents"
SUITE = """from qutip import basis, entropy_vn

def test_entropy_of_pure_state():
    assert abs(entropy_vn(basis(2, 0))) < 1e-10
"""


class ScriptedChat:
    """A tool call followed by a final message once its result comes back."""
    def __init__(self):
        self.calls = 0
        self.tool = None

    def __call__(self, body):
        assert body["model"] == "DeepSeek" and not body["stream"]
        tools = {t["function"]["name"] for t in body["tools"]}
        if self.calls == 0:
            if "Write" in tools:
                self.tool = "Write"
                args = dict(file_path=str(Path.cwd() / "test_generated.py"), content=SUITE)
            else:
                command = "printf %s " + shlex.quote(SUITE) + " > test_generated.py"
                if "exec_command" in tools:
                    self.tool, args = "exec_command", dict(cmd=command)
                elif "Bash" in tools:
                    self.tool, args = "Bash", dict(command=command)
                elif "shell_command" in tools:
                    self.tool, args = "shell_command", dict(command=command)
                else:
                    raise ValueError("No compatible write tool")
            function = dict(name=self.tool, arguments=json.dumps(args))
            call = dict(type="function", id="call_smoke", function=function)
            message = dict(role="assistant", content="", tool_calls=[call])
            reason = "tool_calls"
        else:
            assert self.calls == 1
            assert any(m["role"] == "tool" and m.get("tool_call_id") == "call_smoke"
                       for m in body["messages"])
            message, reason = dict(role="assistant", content="Done."), "stop"
        self.calls += 1
        return json.dumps(dict(choices=[dict(message=message, finish_reason=reason)],
                               usage=dict(prompt_tokens=100, completion_tokens=50, total_tokens=150))).encode()


def run_cli(protocol, port, ticket):
    url = f"http://127.0.0.1:{port}"
    prompt = "Create test_generated.py in the current directory for qutip.entropy."
    env = dict(os.environ, HOME=str(Path.cwd()), NO_PROXY="*")
    if protocol == "messages":
        env.update(ANTHROPIC_BASE_URL=url, ANTHROPIC_AUTH_TOKEN=ticket,
                   ANTHROPIC_MODEL="DeepSeek", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                   CLAUDE_CODE_ENABLE_TELEMETRY="0", CLAUDE_CODE_MAX_RETRIES="0",
                   API_TIMEOUT_MS="10000")
        cmd = ["claude", "-p", prompt, "--bare", "--model", "DeepSeek", "--max-turns", "3",
               "--permission-mode", "acceptEdits", "--allowedTools", "Bash",
               "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    else:
        env.update(CODEX_HOME=str(Path.cwd()), MOCK_RELAY_KEY=ticket)
        Path("config.toml").write_text(f"""model = "DeepSeek"
model_provider = "offline"
[model_providers.offline]
name = "offline"
base_url = "{url}/v1"
wire_api = "responses"
env_key = "MOCK_RELAY_KEY"
request_max_retries = 0
stream_max_retries = 0
""")
        # The agents image does not support nested bwrap. As in the B8 runner,
        # rely on the outer non-root container, here also fully disconnected.
        cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--json",
               "--dangerously-bypass-approvals-and-sandbox", prompt]
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=45, stdin=subprocess.DEVNULL)
    if result.returncode or not Path("test_generated.py").is_file():
        if Path("smoke.relay.json").exists():
            print(Path("smoke.relay.json").read_text()[:1200])
        print((result.stdout[-800:] + result.stderr[-400:]).replace(ticket, "[local]"), flush=True)
        raise RuntimeError(f"{protocol} CLI failed to write suite, rc={result.returncode}")
    if protocol == "messages":
        usage = json.loads(result.stdout)["usage"]
    else:
        records = map(json.loads, result.stdout.splitlines())
        usage = next(r["usage"] for r in records if r["type"] == "turn.completed")
    return usage["input_tokens"] + usage["output_tokens"]


def exercise(protocol):
    from agent_relay import relay, SuiteSnapshots
    from token_guard import Guard
    guard, mock, snapshots = Guard(100000), ScriptedChat(), SuiteSnapshots()
    snapshots.workspace = Path.cwd()
    journal = Path("smoke.relay.json")
    with relay(guard, "DeepSeek", mock, snapshots=snapshots, journal=journal,
               protocol=protocol) as (port, ticket):
        client_total = run_cli(protocol, port, ticket)
    assert mock.calls == 2 and snapshots.latest.strip() == SUITE.strip()
    assert guard.audit(client_total)["observed_total"] == 300
    report = json.loads(journal.read_text())
    assert report["charged"] == 300 and report["stage"] == "closed"
    assert report["protocol"] == protocol and report["adapted"]
    assert len(report["translations"]) == 2 and not report["failures"]
    assert mock.tool in report["translations"][0]["forwarded_tools"]
    subprocess.run([sys.executable, "-m", "pytest", "-q", "test_generated.py"], check=True, timeout=30)
    print(json.dumps(dict(protocol=protocol, tool=mock.tool, mock_calls=mock.calls,
                          mock_tokens=report["charged"], cli_tokens=client_total,
                          suite=report["snapshots"])))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--inside":
        if not Path("/.dockerenv").exists() or sys.argv[2] not in ("messages", "responses"):
            raise RuntimeError("Container only")
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            exercise(sys.argv[2])
        return
    files = ["agent_relay.py", "cli_protocols.py", "token_guard.py", "exp2_run_store.py", "smoke_cli_relay.py"]
    cmd = ["docker", "run", "--rm", "--pull=never", "--network=none", "--user=agent",
           "--cap-drop=ALL", "--security-opt=no-new-privileges", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    for file in files:
        cmd.extend(["-v", f"{Path(__file__).resolve().with_name(file)}:/smoke/{file}:ro"])
    failures = []
    for protocol in ("messages", "responses"):
        print(f"Testing {protocol} in {IMAGE}", flush=True)
        result = subprocess.run(cmd + [IMAGE, "python", "/smoke/smoke_cli_relay.py", "--inside", protocol])
        if result.returncode:
            failures.append(protocol)
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
