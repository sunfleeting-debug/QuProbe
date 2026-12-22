#!/usr/bin/env python3
"""Windows Local Isolated-Docker Runner for Unseen-20 B7_claude_code_200t & B5_swe_agent_200t.

Guarantees:
  - ZERO bytes modified in any sealed directory (`exp2_unseen20_v2/runs_deepseek/`,
    `agent_eval/`, `sota_eval/`, `b6_fair_and_plugin/`, `ablation_pure_feedback/`) or
    frozen benchmark scripts.
  - All outputs live strictly in `exp2_unseen20_v2/agent_200t_eval/`.
  - NO CC Switch required: uses `quantum_repo_bench_v1/agent_suite/qrb_api_proxy.py` on
    the Windows host (5-key round-robin + per-key 429 cooldown + AIMD pacing) routing
    BOTH `/v1/messages` (native Anthropic API for Claude Code) and `/v1/chat/completions`
    (OpenAI API for SWE-agent) directly to `https://api.chat.csu.edu.cn`.
  - Uses the exact immutable `sweagent-qrb/{qiskit,qutip,pennylane,cirq}:latest` Docker
    images inside an air-gapped `--internal` Docker network (`qtb_win_isolated_net`) via
    `qtb_win_proxy_bridge` (zero raw API keys inside any container, zero internet egress).
  - Preserves 100% identical `TASK.md`, `sweagent_testgen.yaml` (LF tools), leakage audit,
    and frozen grading stack (`exp2_grading.py`, `equiv_fp_eval.py`, `qsemcov.py`) —
    relaxing ONLY the turn/call cap (`30 -> 200`, `timeout = 1800s`, `max_output_tokens = 32768`).
"""
from __future__ import annotations

import os

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import concurrent.futures
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import queue
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
QRB_ROOT = ROOT / "quantum_repo_bench_v1"
QRB_SUITE = QRB_ROOT / "agent_suite"
for _p in (BENCH_DIR, QRB_SUITE, QRB_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import docker_isolation as di  # noqa: E402
import exp2_run_store as store  # noqa: E402
import qrb_api_proxy as px  # noqa: E402
from equiv_fp_eval import CONFIRMED_TRANSFORMS, evaluate_equiv_fp  # noqa: E402
from exp2_grading import IncompleteGrade, grade_test_suite  # noqa: E402
from qsemcov import run_qsemcov  # noqa: E402
from quantum_mutator import MutantSpec  # noqa: E402
from run_exp1_v3_baselines import (  # noqa: E402
    _salvage_code_from_logs,
    audit_agent_leakage,
    build_agent_task_prompt,
    run_proc_tree_safe,
)

DEFAULT_EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
DEFAULT_OUT_DIR = DEFAULT_EXP2_DIR / "agent_200t_eval"
DEFAULT_KEYS_FILE = Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\d7b2ef8d-1ff2-4df6-bbcd-a00dd9c5e093\scratch\csu_api_keys.txt"
)
SWEAGENT_EXE = ROOT / ".venv-sweagent" / "Scripts" / "sweagent.exe"
SWEAGENT_TOOLS_LF = QRB_SUITE / "sweagent_tools_lf"
SWEAGENT_REPO = (
    ROOT / "baselines" / "SWE-agent"
    if (ROOT / "baselines" / "SWE-agent").is_dir()
    else QRB_SUITE / "vendor" / "SWE-agent"
)

WIN_ISOLATED_NET = "qtb_win_isolated_net"
WIN_BRIDGE_CONTAINER = "qtb_win_proxy_bridge"
WIN_SLOT_PORT_BASE = 18300
ALL_ARMS = ["B7_claude_code_200t", "B5_swe_agent_200t"]


def safe_mod_id(mod_import: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", mod_import)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def docker_image_for_fw(fw: str) -> str:
    fw_l = (fw or "").lower()
    if fw_l in ("qiskit", "qutip", "pennylane", "cirq"):
        return f"sweagent-qrb/{fw_l}:latest"
    return "sweagent-qrb/classical:latest"


def _is_infra_white_sheet(code: str, meta: dict[str, Any]) -> bool:
    if code and code.strip():
        return False
    if meta.get("timed_out", False):
        return False
    if int(meta.get("total_tokens", 0)) == 0:
        return True
    if int(meta.get("rc", 0)) != 0 and int(meta.get("api_calls", 0)) == 0:
        return True
    return False


def _load_manifest_and_mutants(
    exp2_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[MutantSpec]], dict[str, Any]]:
    manifest = json.loads((exp2_dir / "exp2_manifest.json").read_text(encoding="utf-8"))
    raw_muts = json.loads((exp2_dir / "exp2_frozen_mutants.json").read_text(encoding="utf-8"))
    mutants_by_mod = {
        mi: [MutantSpec(**item) for item in mlist]
        for mi, mlist in raw_muts.items()
    }
    return list(manifest["quantum_modules"]), mutants_by_mod, manifest


def _wait_swerex_alive(port: int, auth_token: str, timeout_sec: float = 40.0) -> None:
    deadline = time.monotonic() + timeout_sec
    url = f"http://127.0.0.1:{port}/is_alive"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err = ""
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers={"X-API-Key": auth_token})
            with opener.open(req, timeout=2.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.3)
    raise TimeoutError(f"swerex-remote on 127.0.0.1:{port} did not become alive within {timeout_sec}s: {last_err}")


# ---------------------------------------------------------------------------
# 0-API Preflight (Windows Docker Desktop + Bridge + Airgap + swerex-remote)
# ---------------------------------------------------------------------------

def run_preflight(exp2_dir: Path, keys_file: Path, upstream: str) -> dict[str, Any]:
    report: dict[str, Any] = {"ok": True, "checks": {}}

    # 1. Required files & 5 API keys
    for label, p in [
        ("keys_file", keys_file),
        ("sweagent_exe", SWEAGENT_EXE),
        ("sweagent_tools_lf", SWEAGENT_TOOLS_LF / "submit"),
        ("sweagent_cfg", BENCH_DIR / "sweagent_testgen.yaml"),
        ("sweagent_repo", SWEAGENT_REPO),
    ]:
        if not p.exists():
            raise RuntimeError(f"Preflight missing {label}: {p}")

    keys = [
        ln.strip()
        for ln in keys_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(keys) < 1:
        raise RuntimeError(f"No API keys loaded from {keys_file}")
    report["checks"]["key_count"] = len(keys)
    print(f"[preflight] keys={len(keys)}, sweagent_exe & LF tools OK", flush=True)

    # 2. Verify all 20 frozen modules & 4 local venvs & 400 mutants
    mods, mutants_by_mod, _ = _load_manifest_and_mutants(exp2_dir)
    mut_total = 0
    for mod in mods:
        mi = mod["module_import"]
        mp = Path(mod["module_path"])
        tp = Path(mod["target_python"])
        if not mp.is_file() or not tp.is_file():
            raise RuntimeError(f"Missing target file or python for {mi}: {mp} / {tp}")
        for ms in mutants_by_mod[mi]:
            compile(ms.mutated_source, f"<mut:{ms.mutant_id}>", "exec")
            mut_total += 1
    report["checks"]["modules_verified"] = len(mods)
    report["checks"]["mutants_verified"] = mut_total
    print(f"[preflight] 20/20 local modules & venvs + {mut_total} frozen mutants OK", flush=True)

    # 3. Verify all 4 immutable Docker images + qrb-base:py311
    img_ids: dict[str, str] = {}
    for img in [
        di.BASE_IMAGE,
        "sweagent-qrb/qiskit:latest",
        "sweagent-qrb/qutip:latest",
        "sweagent-qrb/pennylane:latest",
        "sweagent-qrb/cirq:latest",
    ]:
        p = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", img],
            capture_output=True, text=True, timeout=15,
        )
        if p.returncode != 0 or not p.stdout.strip():
            raise RuntimeError(f"Missing required Docker image: {img}")
        img_ids[img] = p.stdout.strip()
    report["checks"]["docker_images"] = img_ids
    print(f"[preflight] All 5 Docker images present (exact immutable IDs verified)", flush=True)

    # 4. 0-API Proxy + Air-gapped Bridge + Container Write + swerex-remote Smoke Test
    srv, proxy_port, proxy_token, _state = px.start_proxy_in_thread(
        host="127.0.0.1",
        port=0,
        upstream=upstream,
        keys=keys,
        force_model="DeepSeek",
        thinking="default",
        log_file=None,
    )
    smoke_ws = Path(tempfile.mkdtemp(prefix="qtb_win_smoke_ws_"))
    smoke_cname = f"qtb-win-smoke-{uuid.uuid4().hex[:6]}"
    swerex_cname = f"qtb-win-swerex-{uuid.uuid4().hex[:6]}"
    try:
        bridge = di.start_bridge(
            proxy_port,
            container_name=WIN_BRIDGE_CONTAINER,
            isolated_net=WIN_ISOLATED_NET,
            slot_count=2,
            slot_port_base=WIN_SLOT_PORT_BASE,
        )
        internal_url = bridge["internal_proxy_url"]

        # 4a. Test B7 path: --user agent write /workspace + reach qrb-proxy/healthz + AIRGAP_OK
        p1 = subprocess.run(
            [
                "docker", "run", "--rm",
                "--name", smoke_cname,
                "--user", "agent",
                "--network", WIN_ISOLATED_NET,
                "-v", f"{smoke_ws}:/workspace",
                "-w", "/workspace",
                "-e", "HOME=/home/agent",
                "-e", "NO_PROXY=qrb-proxy,localhost,127.0.0.1,*",
                "sweagent-qrb/qiskit:latest",
                "bash", "-c",
                "echo ok > /workspace/agent_write_check.txt && "
                f"python -c \"import urllib.request, json; d=json.loads(urllib.request.urlopen('{internal_url}/healthz', timeout=5).read()); assert d['ok'] and d['n_keys']=={len(keys)}; print('PROXY_OK', d['n_keys'])\" && "
                "claude --version && "
                "(python -c \"import urllib.request; urllib.request.urlopen('https://example.com', timeout=2)\" 2>/dev/null && echo LEAK_NET || echo AIRGAP_OK)",
            ],
            capture_output=True, text=True, timeout=45,
        )
        out1 = p1.stdout.strip()
        if (
            p1.returncode != 0
            or "PROXY_OK" not in out1
            or "AIRGAP_OK" not in out1
            or not (smoke_ws / "agent_write_check.txt").exists()
        ):
            raise RuntimeError(
                f"B7 airgap/proxy smoke failed (rc={p1.returncode}):\nSTDOUT:\n{out1}\nSTDERR:\n{p1.stderr}"
            )

        # 4b. Test B5 path: DockerDeployment container startup & label cleanup (0-API)
        p2 = subprocess.run(
            [
                "docker", "run", "--rm",
                "--name", swerex_cname,
                "--label", "qtb_run=preflight_smoke",
                "--cpus=2", "--memory=2g",
                "sweagent-qrb/qiskit:latest",
                "bash", "-c", "test -x /usr/local/bin/swerex-remote && python -c 'import qiskit, pytest; print(\"B5_DOCKER_OK\")'",
            ],
            capture_output=True, text=True, timeout=30,
        )
        if p2.returncode != 0 or "B5_DOCKER_OK" not in p2.stdout:
            raise RuntimeError(f"B5 Docker smoke failed (rc={p2.returncode}): {p2.stderr}")
        report["checks"]["bridge_smoke"] = out1.splitlines() + ["B5_DOCKER_OK"]
        print(f"[preflight] 0-API Airgap + Proxy ({len(keys)} keys) + --user agent write + B5 DockerDeployment OK", flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", smoke_cname, swerex_cname], capture_output=True)
        di.stop_bridge(WIN_BRIDGE_CONTAINER)
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        shutil.rmtree(smoke_ws, ignore_errors=True)

    return report


# ---------------------------------------------------------------------------
# B7_claude_code_200t (Windows Docker, --max-turns 200, 1800s, 5-key proxy)
# ---------------------------------------------------------------------------

def run_b7_claude_200t_win(
    mod: dict[str, Any],
    *,
    proxy_url: str,
    proxy_token: str,
    model: str,
    max_turns: int,
    timeout_sec: int,
    cpus: str,
    memory: str,
    raw_log_path: Path,
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    mi = mod["module_import"]
    fw = mod["framework"]
    img_tag = docker_image_for_fw(fw)
    src = Path(mod["module_path"]).read_text(encoding="utf-8", errors="replace")

    ws_dir = Path(tempfile.mkdtemp(prefix=f"qtb_b7_{safe_mod_id(mi)[:22]}_"))
    cfg_dir = Path(tempfile.mkdtemp(prefix=f"qtb_b7cfg_{safe_mod_id(mi)[:18]}_"))
    cname = f"qtb-win-b7-{int(time.time()*1000)%10000000}-{uuid.uuid4().hex[:6]}"
    try:
        (ws_dir / "target_source_readonly.py").write_text(src, encoding="utf-8")
        (ws_dir / "TASK.md").write_text(build_agent_task_prompt(mi, "python"), encoding="utf-8")

        settings = {
            "env": {
                "ANTHROPIC_BASE_URL": proxy_url,
                "ANTHROPIC_API_KEY": proxy_token,
                "ANTHROPIC_AUTH_TOKEN": proxy_token,
                "ANTHROPIC_MODEL": model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
                "API_TIMEOUT_MS": "300000",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32768",
                "DISABLE_AUTOUPDATER": "1",
                "DISABLE_TELEMETRY": "1",
            }
        }
        (cfg_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        (cfg_dir / "empty_mcp.json").write_text(json.dumps({"mcpServers": {}}, indent=2), encoding="utf-8")

        short_prompt = (
            "Read TASK.md and target_source_readonly.py in the current directory. "
            "Write a comprehensive pytest test suite in test_generated.py, verify it passes using "
            "'python -m pytest -q test_generated.py', and finish. Do not search or read files outside this directory."
        )
        cmd = [
            "docker", "run", "--rm",
            "--name", cname,
            "--user", "agent",
            "--network", WIN_ISOLATED_NET,
            f"--cpus={cpus}",
            f"--memory={memory}",
            "--pids-limit=256",
            "-v", f"{ws_dir}:/workspace",
            "-v", f"{cfg_dir}:/agent_cfg:ro",
            "-w", "/workspace",
            "-e", "HOME=/home/agent",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "NO_PROXY=qrb-proxy,localhost,127.0.0.1,*",
            "-e", "no_proxy=qrb-proxy,localhost,127.0.0.1,*",
            "-e", f"ANTHROPIC_BASE_URL={proxy_url}",
            "-e", f"ANTHROPIC_API_KEY={proxy_token}",
            "-e", f"ANTHROPIC_AUTH_TOKEN={proxy_token}",
            "-e", f"ANTHROPIC_MODEL={model}",
            img_tag,
            "claude", "-p", short_prompt,
            "--bare",
            "--settings", "/agent_cfg/settings.json",
            "--mcp-config", "/agent_cfg/empty_mcp.json",
            "--strict-mcp-config",
            "--dangerously-skip-permissions",
            "--disallowedTools", "WebSearch,WebFetch",
            "--output-format", "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--max-turns", str(int(max_turns)),
        ]
        rc, stdout, stderr, timed_out = run_proc_tree_safe(
            cmd, cwd=ws_dir, env=os.environ.copy(), timeout_sec=timeout_sec
        )

        raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        redacted_out = stdout.replace(proxy_token, "<REDACTED_PROXY_TOKEN>")
        redacted_err = stderr.replace(proxy_token, "<REDACTED_PROXY_TOKEN>")
        raw_log_path.write_text(redacted_out, encoding="utf-8", errors="replace")

        in_tok = out_tok = turns = 0
        fallback_in = fallback_out = fallback_turns = 0
        for line in stdout.splitlines():
            try:
                obj = json.loads(line)
                if obj.get("type") == "result":
                    u = obj.get("usage") or {}
                    in_tok = (
                        int(u.get("input_tokens", 0))
                        + int(u.get("cache_read_input_tokens", 0))
                        + int(u.get("cache_creation_input_tokens", 0))
                    )
                    out_tok = int(u.get("output_tokens", 0))
                    turns = int(obj.get("num_turns", 0))
                elif obj.get("type") == "assistant":
                    u = (obj.get("message") or {}).get("usage") or {}
                    if u:
                        fallback_turns += 1
                        fallback_in += (
                            int(u.get("input_tokens", 0))
                            + int(u.get("cache_read_input_tokens", 0))
                            + int(u.get("cache_creation_input_tokens", 0))
                        )
                        fallback_out += int(u.get("output_tokens", 0))
            except Exception:
                pass
        if in_tok == 0 and fallback_in > 0:
            in_tok, out_tok, turns = fallback_in, fallback_out, fallback_turns

        test_code = ""
        cand = ws_dir / "test_generated.py"
        if cand.exists():
            test_code = cand.read_text(encoding="utf-8", errors="replace")
        else:
            for pyf in sorted(ws_dir.glob("test_*.py")):
                test_code = pyf.read_text(encoding="utf-8", errors="replace")
                break

        salvaged_from_log = False
        if not test_code:
            sal = _salvage_code_from_logs(stdout)
            if sal:
                test_code = sal
                salvaged_from_log = True

        leak_audit = audit_agent_leakage(stdout)
        meta = {
            "rc": rc,
            "timed_out": timed_out,
            "salvaged_from_log": salvaged_from_log,
            "api_calls": turns,
            "max_turns_budget": int(max_turns),
            "timeout_sec_budget": int(timeout_sec),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "gen_wall_sec": round(time.perf_counter() - t0, 2),
            "docker_image": img_tag,
            "execution_mode": "docker_win_isolated_5key_proxy",
            "stdout_tail": redacted_out[-500:],
            "stderr_tail": redacted_err[-300:],
            **leak_audit,
        }
        return test_code, meta
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        shutil.rmtree(ws_dir, ignore_errors=True)
        shutil.rmtree(cfg_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# B5_swe_agent_200t (Windows DockerDeployment, thinking=on, temp=0.6, 200 calls, 1800s)
# ---------------------------------------------------------------------------

def _cids_by_label(run_uid: str) -> list[str]:
    p = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label=qtb_run={run_uid}"],
        capture_output=True, text=True, timeout=15,
    )
    return [x.strip() for x in p.stdout.splitlines() if x.strip()]


def run_b5_sweagent_200t_win(
    mod: dict[str, Any],
    *,
    proxy_port: int,
    proxy_token: str,
    model: str,
    call_limit: int,
    timeout_sec: int,
    cpus: str,
    memory: str,
    traj_out_dir: Path,
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    mi = mod["module_import"]
    fw = mod["framework"]
    img_tag = docker_image_for_fw(fw)
    src = Path(mod["module_path"]).read_text(encoding="utf-8", errors="replace")

    td = Path(tempfile.mkdtemp(prefix=f"qtb_b5_{safe_mod_id(mi)[:22]}_"))
    repo_dir = td / "repo"
    repo_dir.mkdir()
    out_dir = traj_out_dir / safe_mod_id(mi)
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_uid = f"b5_{int(time.time()*1000)%10000000}_{uuid.uuid4().hex[:8]}"
    try:
        (repo_dir / "target_source_readonly.py").write_text(src, encoding="utf-8")
        (repo_dir / "test_generated.py").write_text("# Write pytest unit tests below.\n", encoding="utf-8")
        subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "bench@local"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "bench"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)

        prob_path = td / "problem.md"
        prob_path.write_text(
            build_agent_task_prompt(mi, "python")
            + "\nOnce all tests in `test_generated.py` pass with `python -m pytest -q test_generated.py`, immediately call `submit`.\n",
            encoding="utf-8",
        )

        # Keep exact sweagent_testgen.yaml prompt/tool structure with LF-clean tools,
        # but enable thinking + max_tokens=32768 (matching B7/B8 & run_all_247.ps1 --thinking on)
        # so DeepSeek does not collapse into a blank-thought greedy bash repetition loop.
        tools_posix = SWEAGENT_TOOLS_LF.resolve().as_posix()
        cfg_txt = (BENCH_DIR / "sweagent_testgen.yaml").read_text(encoding="utf-8")
        cfg_txt = cfg_txt.replace("- path: tools/registry", f"- path: {tools_posix}/registry")
        cfg_txt = cfg_txt.replace("- path: tools/edit_anthropic", f"- path: {tools_posix}/edit_anthropic")
        cfg_txt = cfg_txt.replace("- path: tools/submit", f"- path: {tools_posix}/submit")
        cfg_txt = cfg_txt.replace(
            "  model:\n    completion_kwargs:\n      extra_body:\n        chat_template_kwargs:\n          enable_thinking: false",
            "  model:\n    completion_kwargs:\n      max_tokens: 32768",
        )
        cfg_path = td / "sweagent_testgen_win.yaml"
        cfg_path.write_text(cfg_txt, encoding="utf-8", newline="\n")

        reg_path = td / "registry.json"
        reg_path.write_text(
            json.dumps(
                {
                    f"openai/{model}": {
                        "max_tokens": 128000,
                        "max_input_tokens": 120000,
                        "max_output_tokens": 32768,
                        "input_cost_per_token": 0.0,
                        "output_cost_per_token": 0.0,
                        "litellm_provider": "openai",
                        "mode": "chat",
                        "supports_function_calling": True,
                    }
                }
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(k, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        docker_args_json = json.dumps([
            f"--cpus={cpus}",
            f"--memory={memory}",
            "--pids-limit=256",
            "--label", f"qtb_run={run_uid}",
        ])
        cmd = [
            str(SWEAGENT_EXE), "run",
            "--config", str(cfg_path),
            "--env.deployment.type", "docker",
            "--env.deployment.image", img_tag,
            "--env.deployment.pull", "never",
            "--env.deployment.docker_args", docker_args_json,
            "--env.repo.type", "local",
            "--env.repo.path", str(repo_dir),
            "--problem_statement.type", "text_file",
            "--problem_statement.path", str(prob_path),
            "--problem_statement.id", safe_mod_id(mi),
            "--agent.model.name", f"openai/{model}",
            "--agent.model.api_base", f"http://127.0.0.1:{proxy_port}/v1",
            "--agent.model.api_key", proxy_token,
            "--agent.model.litellm_model_registry", str(reg_path),
            "--agent.model.per_instance_cost_limit", "0",
            "--agent.model.total_cost_limit", "0",
            "--agent.model.per_instance_call_limit", str(int(call_limit)),
            "--agent.model.temperature", "0.6",
            "--output_dir", str(out_dir),
        ]
        rc, _stdout, stderr, timed_out = run_proc_tree_safe(
            cmd, cwd=SWEAGENT_REPO, env=env, timeout_sec=timeout_sec
        )

        # Extract test_generated.py from .patch cleanly (applied onto repo_dir)
        test_code = ""
        cand = repo_dir / "test_generated.py"
        patches = list(out_dir.rglob("*.patch"))
        if patches:
            patch_txt = patches[0].read_text(encoding="utf-8", errors="replace")
            if patch_txt.strip():
                p_apply = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", str(patches[0])],
                    cwd=str(repo_dir), capture_output=True, text=True,
                )
                if p_apply.returncode == 0 and cand.exists():
                    raw_txt = cand.read_text(encoding="utf-8", errors="replace")
                    if raw_txt.strip() and raw_txt.strip() != "# Write pytest unit tests below.":
                        test_code = raw_txt
                if not test_code:
                    for pyf in sorted(repo_dir.glob("test_*.py")):
                        raw_txt = pyf.read_text(encoding="utf-8", errors="replace")
                        if raw_txt.strip() and raw_txt.strip() != "# Write pytest unit tests below.":
                            test_code = raw_txt
                            break

        # Fallback 1: salvage directly from our labeled container if SWE-agent timed out before submitting
        for cid in _cids_by_label(run_uid):
            if not test_code:
                salvage = td / "salvaged_test.py"
                cp = subprocess.run(
                    ["docker", "cp", f"{cid}:/repo/test_generated.py", str(salvage)],
                    capture_output=True, text=True, timeout=15,
                )
                if cp.returncode == 0 and salvage.exists():
                    raw_txt = salvage.read_text(encoding="utf-8", errors="replace")
                    if raw_txt.strip() and raw_txt.strip() != "# Write pytest unit tests below.":
                        test_code = raw_txt
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=15)

        in_tok = out_tok = api_calls = 0
        exit_status = "timeout" if timed_out else "unknown"
        leak_audit = {"leakage_detected": False, "leakage_hits": []}
        trajs = list(out_dir.rglob("*.traj"))
        if trajs:
            traj_raw = trajs[0].read_text(encoding="utf-8", errors="replace")
            leak_audit = audit_agent_leakage(traj_raw)
            try:
                tdata = json.loads(traj_raw)
                ms = tdata.get("info", {}).get("model_stats", {}) or {}
                in_tok = int(ms.get("tokens_sent", 0))
                out_tok = int(ms.get("tokens_received", 0))
                api_calls = int(ms.get("api_calls", 0))
                exit_status = str(tdata.get("info", {}).get("exit_status", exit_status))
            except Exception:
                pass

        salvaged_from_log = False
        if not test_code and trajs:
            sal = _salvage_code_from_logs(trajs[0].read_text(encoding="utf-8", errors="replace"))
            if sal:
                test_code = sal
                salvaged_from_log = True

        redacted_err = stderr.replace(proxy_token, "<REDACTED_PROXY_TOKEN>")
        meta = {
            "rc": rc,
            "exit_status": exit_status,
            "timed_out": timed_out,
            "salvaged_from_log": salvaged_from_log,
            "api_calls": api_calls,
            "call_limit_budget": int(call_limit),
            "timeout_sec_budget": int(timeout_sec),
            "thinking_mode": "on",
            "temperature": 0.6,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "gen_wall_sec": round(time.perf_counter() - t0, 2),
            "docker_image": img_tag,
            "execution_mode": "docker_win_deployment_5key_proxy",
            "stderr_tail": redacted_err[-300:],
            **leak_audit,
        }
        return test_code, meta
    finally:
        for cid in _cids_by_label(run_uid):
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=15)
        shutil.rmtree(td, ignore_errors=True)


# ---------------------------------------------------------------------------
# Offline Grading & Summary / SHA-256 Sealing
# ---------------------------------------------------------------------------

def grade_one_record(
    runs_dir: Path,
    entry: dict[str, Any],
    arm: str,
    mod: dict[str, Any],
    mutants: list[MutantSpec],
) -> dict[str, Any]:
    mi = mod["module_import"]
    record_path = store.path_for(runs_dir, arm, mi, ".json")
    pending = store.path_for(runs_dir, arm, mi, ".pending.json")
    code = entry["codes"][arm]
    suite_hash = sha256_str(code)
    raw_mutants = [asdict(m) for m in mutants]

    if record_path.exists():
        try:
            rec = store.read_json(record_path)
            store.validate_record(rec, entry, arm, mod, raw_mutants, CONFIRMED_TRANSFORMS)
            pending.unlink(missing_ok=True)
            return rec
        except Exception:
            record_path.unlink(missing_ok=True)

    try:
        grade = grade_test_suite(code, mod, mutants)
        no_baseline = (
            grade["sandbox"]["verdict"] != "VALID_PASS"
            and grade["testcase_stats"]["passed"] == 0
            and grade["passing_only_sandbox"]["verdict"] == "EMPTY_OUTPUT"
        )
        if code.strip() and not no_baseline:
            for attempt in range(2):
                eq = evaluate_equiv_fp(code, mi, Path(mod["target_python"]), override_file=mod["module_path"])
                if (
                    eq.get("error") == "no_valid_baseline"
                    and eq.get("stage") == "baseline"
                    and grade["testcase_stats"]["passed"] == 0
                    and grade["sandbox"]["verdict"] != "VALID_PASS"
                ):
                    no_baseline = True
                    break
                try:
                    store.validate_eq(eq, code, CONFIRMED_TRANSFORMS)
                    break
                except store.InvalidCache:
                    if attempt:
                        raise
        if not code.strip() or no_baseline:
            eq = {
                "incomplete": False,
                "status": "not_applicable",
                "reason": "no_valid_baseline" if code.strip() else "empty_test_code",
                "total_triggered_checks": 0,
                "total_false_positives": 0,
                "overall_equiv_fp_pct": None,
                "per_transform": {},
                "uncertain_contract_audit": {"triggered_tests": 0, "false_positive_tests": 0},
            }

        qsem_obs: dict[str, Any] = {}
        try:
            if code.strip() and not no_baseline:
                qsem_obs = run_qsemcov(code, mi, Path(mod["module_path"]), Path(mod["target_python"]))
        except Exception as exc:
            qsem_obs = {"error": str(exc)[:200]}

        rec = store.make_record(entry, arm, mod, grade, eq)
        rec["qsemcov_posthoc"] = qsem_obs
        rec["suite_sha256"] = suite_hash
        rec["record_sha256"] = store.digest(rec)
        store.validate_record(rec, entry, arm, mod, raw_mutants, CONFIRMED_TRANSFORMS)
        store.atomic_json(record_path, rec)
        pending.unlink(missing_ok=True)
        return rec
    except Exception as exc:
        err_s = str(exc) if isinstance(exc, (IncompleteGrade, store.InvalidCache)) else f"{type(exc).__name__}: {exc}"
        store.atomic_json(
            pending,
            {
                "status": "incomplete",
                "method": arm,
                "module_import": mi,
                "generation_sha256": entry["sha256"],
                "error": err_s,
            },
        )
        raise


def write_summary_and_seal(
    out_dir: Path,
    runs_dir: Path,
    arms: list[str],
    mods: list[dict[str, Any]],
) -> None:
    summary: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "host": os.environ.get("COMPUTERNAME", "windows-local"),
        "arms": {},
        "per_module": {},
    }
    md_lines = [
        "# Unseen-20 B7 & B5 Relaxed Budget (200 Turns / 1800s, Windows Local 5-Key Proxy) Summary",
        "",
        f"- Generated: `{summary['generated_at']}`",
        "- Protocol: `Unseen-20` frozen 400 mutants (`114 QTM` + `286 CLS`), `DeepSeek`, `max_turns=200`, `timeout=1800s`, 5-key AIMD proxy (no CC Switch), isolated Docker (`sweagent-qrb/*`).",
        "",
        "| Arm | VP | LC / BC | PO-Mut (400) | PO-QMut Micro / Macro (114) | Q-SemCov% | All-EqFP | Avg Calls | Hit>=200 | Empty | Leak | Avg Tok | QTM / 100k Tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    complete_all = True
    for arm in arms:
        recs = []
        missing = []
        for mod in mods:
            mi = mod["module_import"]
            rp = store.path_for(runs_dir, arm, mi, ".json")
            if rp.is_file():
                recs.append(store.read_json(rp))
            else:
                missing.append(mi)
        if missing:
            complete_all = False
        if not recs:
            continue
        n = len(recs)
        vp = sum(1 for r in recs if r["sandbox"]["verdict"] == "VALID_PASS")
        empty = sum(1 for r in recs if r["sandbox"]["verdict"] == "EMPTY_OUTPUT")
        lc = sum(r["passing_only_sandbox"]["valid_line_coverage_pct"] for r in recs) / n
        bc = sum(r["passing_only_sandbox"]["valid_branch_coverage_pct"] for r in recs) / n
        mut_k = sum(r["passing_only_mutation"]["killed_total"] for r in recs)
        mut_t = sum(r["passing_only_mutation"]["total_fixed_mutants"] for r in recs)
        q_k = sum(r["passing_only_mutation"]["quantum_killed"] for r in recs)
        q_t = sum(r["passing_only_mutation"]["quantum_fixed_mutants"] for r in recs)
        q_macro = sum(r["passing_only_mutation"]["fixed_quantum_mutation_score_pct"] for r in recs) / n
        eq_fp = sum(int((r.get("equiv_fp") or {}).get("total_false_positives", 0)) for r in recs)
        eq_tr = sum(int((r.get("equiv_fp") or {}).get("total_triggered_checks", 0)) for r in recs)
        qsc_vals = [
            float(r["qsemcov_posthoc"]["qsemcov_pct"])
            for r in recs
            if isinstance(r.get("qsemcov_posthoc"), dict) and r["qsemcov_posthoc"].get("qsemcov_pct") is not None
        ]
        qsc_avg = (sum(qsc_vals) / len(qsc_vals)) if qsc_vals else 0.0
        calls_list = [int(r["gen_meta"].get("api_calls", 0)) for r in recs]
        hit200 = sum(1 for c in calls_list if c >= 200)
        leaks = sum(1 for r in recs if r["gen_meta"].get("leakage_detected"))
        tok_sum = sum(int(r["gen_meta"].get("total_tokens", 0)) for r in recs)
        avg_tok = tok_sum / n
        eff = q_k / (tok_sum / 100000.0) if tok_sum > 0 else 0.0

        summary["arms"][arm] = {
            "completed": n,
            "missing": missing,
            "valid_pass": vp,
            "empty_output": empty,
            "lc_pct": round(lc, 2),
            "bc_pct": round(bc, 2),
            "mut_killed": mut_k,
            "mut_total": mut_t,
            "mut_pct": round(100.0 * mut_k / max(mut_t, 1), 2),
            "qtm_killed": q_k,
            "qtm_total": q_t,
            "qtm_micro_pct": round(100.0 * q_k / max(q_t, 1), 2),
            "qtm_macro_pct": round(q_macro, 2),
            "qsemcov_pct": round(qsc_avg, 2),
            "eq_fp": eq_fp,
            "eq_tr": eq_tr,
            "avg_calls": round(sum(calls_list) / n, 1),
            "hit_200": hit200,
            "leaks": leaks,
            "total_tokens": tok_sum,
            "avg_tokens": round(avg_tok, 1),
            "qtm_per_100k_tok": round(eff, 3),
        }
        eq_s = f"{100.0 * eq_fp / eq_tr:.1f}% ({eq_fp}/{eq_tr})" if eq_tr > 0 else "0/0"
        md_lines.append(
            f"| `{arm}` | {vp}/{n} | {lc:.1f} / {bc:.1f} | {100.0*mut_k/max(mut_t,1):.1f}% ({mut_k}) | "
            f"{100.0*q_k/max(q_t,1):.1f}% / {q_macro:.1f}% ({q_k}) | {qsc_avg:.1f}% | {eq_s} | "
            f"{sum(calls_list)/n:.1f} | {hit200}/{n} | {empty} | {leaks} | {avg_tok/1000:.1f}k | {eff:.2f} |"
        )
        for r in recs:
            mi = r["module_import"]
            summary["per_module"].setdefault(mi, {})[arm] = {
                "verdict": r["sandbox"]["verdict"],
                "api_calls": r["gen_meta"].get("api_calls"),
                "timed_out": r["gen_meta"].get("timed_out"),
                "total_tokens": r["gen_meta"].get("total_tokens"),
                "gen_wall_sec": r["gen_meta"].get("gen_wall_sec"),
                "mut_killed": r["passing_only_mutation"]["killed_total"],
                "qtm_killed": r["passing_only_mutation"]["quantum_killed"],
                "qtm_total": r["passing_only_mutation"]["quantum_fixed_mutants"],
                "lc_pct": r["passing_only_sandbox"]["valid_line_coverage_pct"],
                "bc_pct": r["passing_only_sandbox"]["valid_branch_coverage_pct"],
            }

    store.atomic_json(out_dir / "AGENT_200T_SUMMARY.json", summary)
    store.atomic_text(out_dir / "AGENT_200T_SUMMARY.md", "\n".join(md_lines) + "\n")

    if complete_all:
        hashes: dict[str, str] = {}
        for fn in ("AGENT_200T_SUMMARY.json", "AGENT_200T_SUMMARY.md"):
            hashes[fn] = sha256_file(out_dir / fn)
        for arm in arms:
            for mod in mods:
                mi = mod["module_import"]
                for suf in (".json", ".py", ".generated.json"):
                    p = store.path_for(runs_dir, arm, mi, suf)
                    if p.is_file():
                        hashes[f"runs_deepseek/{arm}/{p.name}"] = sha256_file(p)
        store.atomic_json(
            out_dir / "POST_RUN_FINAL_SHA256.json",
            {
                "sealed_at": datetime.now().isoformat(timespec="seconds"),
                "complete": True,
                "arms": arms,
                "total_records": len(arms) * len(mods),
                "sha256": hashes,
            },
        )
        print(f"[SEAL] Complete ({len(arms) * len(mods)} records). Wrote POST_RUN_FINAL_SHA256.json", flush=True)
    else:
        print("[PROGRESS] Partial summary updated (not all records complete yet).", flush=True)


def _grade_arm_batch(
    arm: str,
    mods: list[dict[str, Any]],
    mutants_by_mod: dict[str, list[MutantSpec]],
    runs_dir: Path,
    freeze_id: str,
    grade_workers: int,
) -> list[str]:
    grade_jobs = [
        mod for mod in mods
        if store.path_for(runs_dir, arm, mod["module_import"], ".generated.json").is_file()
    ]
    if not grade_jobs:
        return []
    print(f"\n=== [{arm}] Offline Grading ({len(grade_jobs)}/{len(mods)} modules, grade_workers={grade_workers}) ===", flush=True)
    grade_errors: list[str] = []

    def _grade_one(mod: dict[str, Any]) -> None:
        mi = mod["module_import"]
        entry = store.load_checkpoint(runs_dir, arm, mi, freeze_id)
        rec = grade_one_record(runs_dir, entry, arm, mod, mutants_by_mod[mi])
        po_sb = rec["passing_only_sandbox"]
        po_mu = rec["passing_only_mutation"]
        eq = rec.get("equiv_fp") or {}
        print(
            f"  GRADED [{arm}] {mi:48s} | {rec['sandbox']['verdict']:14s} | "
            f"LC={po_sb['valid_line_coverage_pct']:5.1f}% Mut={po_mu['killed_total']:2d}/{po_mu['total_fixed_mutants']:2d} "
            f"QTM={po_mu['quantum_killed']:2d}/{po_mu['quantum_fixed_mutants']:2d} "
            f"EqFP={eq.get('total_false_positives',0)}/{eq.get('total_triggered_checks',0)} "
            f"calls={rec['gen_meta'].get('api_calls')} tok={rec['gen_meta'].get('total_tokens',0)//1000}k",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=grade_workers) as ex:
        futs = {ex.submit(_grade_one, m): m for m in grade_jobs}
        for fut in concurrent.futures.as_completed(futs):
            mod = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                msg = f"{arm}/{mod['module_import']}: {exc}"
                grade_errors.append(msg)
                print(f"  [GRADE-ERROR] {msg}", flush=True)
    return grade_errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Windows Local Isolated 200-Turn Runner for B7 & B5")
    ap.add_argument("--exp2-dir", type=Path, default=DEFAULT_EXP2_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    ap.add_argument("--arms", nargs="+", default=ALL_ARMS, choices=ALL_ARMS)
    ap.add_argument("--only-modules", nargs="*", default=None)
    ap.add_argument("--model", default="DeepSeek")
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--grade-workers", type=int, default=4)
    ap.add_argument("--cpus", default="2")
    ap.add_argument("--memory", default="2g")
    ap.add_argument("--upstream", default="https://api.chat.csu.edu.cn")
    ap.add_argument("--rc75-retries", type=int, default=12)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--grade-only", action="store_true")
    ns = ap.parse_args()

    out_dir = ns.out_dir
    runs_dir = out_dir / "runs_deepseek"
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    os.environ["OPENAI_API_KEYS_FILE"] = str(ns.keys_file)
    os.environ["OPENAI_KEY_POOL_STATE"] = str(out_dir / ".win_key_pool_state.json")
    os.environ["QRB_PROXY_BIND_HOST"] = "127.0.0.1"

    with store.exclusive_directory(out_dir):
        pf = run_preflight(ns.exp2_dir, ns.keys_file, ns.upstream)
        store.atomic_json(out_dir / "PREFLIGHT_WIN.json", pf)
        if ns.preflight_only:
            print("[preflight-only] ALL CHECKS PASSED.", flush=True)
            return 0

        mods, mutants_by_mod, _ = _load_manifest_and_mutants(ns.exp2_dir)
        if ns.only_modules:
            wanted = set(ns.only_modules)
            mods = [m for m in mods if m["module_import"] in wanted]
        mods.sort(key=lambda m: -int(m.get("exec_lines", 0)))

        freeze_meta = {
            "schema": "exp2_win_agents_200t_v1",
            "model": ns.model,
            "max_turns": int(ns.max_turns),
            "timeout_sec": int(ns.timeout),
            "arms": list(ALL_ARMS),
            "manifest_sha256": sha256_file(ns.exp2_dir / "exp2_manifest.json"),
            "mutants_sha256": sha256_file(ns.exp2_dir / "exp2_frozen_mutants.json"),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "docker_images": pf["checks"]["docker_images"],
        }
        freeze_id = store.digest(freeze_meta)
        freeze_path = out_dir / "PRE_RUN_FREEZE_SHA256.json"
        if not freeze_path.exists():
            store.atomic_json(
                freeze_path,
                {**freeze_meta, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")},
            )
        else:
            freeze_id = store.read_json(freeze_path)["freeze_id"]

        all_grade_errors: list[str] = []

        for arm in ns.arms:
            if not ns.grade_only:
                pending_mods = [
                    m for m in mods
                    if not store.path_for(runs_dir, arm, m["module_import"], ".generated.json").is_file()
                ]
                if not pending_mods:
                    print(f"\n=== [{arm}] Generation already 100% complete ({len(mods)}/{len(mods)}) -> SKIP ===", flush=True)
                else:
                    thinking_mode = "on" if arm == "B5_swe_agent_200t" else "default"
                    mirror_reasoning = (arm == "B5_swe_agent_200t")
                    attempt = 0
                    while pending_mods:
                        print(
                            f"\n=== [{arm}] Generation: {len(pending_mods)}/{len(mods)} pending | "
                            f"workers={ns.workers} turns={ns.max_turns} timeout={ns.timeout}s thinking={thinking_mode} ===",
                            flush=True,
                        )
                        proxy_log = logs_dir / f"proxy_{arm}.jsonl"
                        srv, proxy_port, proxy_token, proxy_state = px.start_proxy_in_thread(
                            host="127.0.0.1",
                            port=0,
                            upstream=ns.upstream,
                            force_model=ns.model,
                            thinking=thinking_mode,
                            mirror_reasoning=mirror_reasoning,
                            log_file=proxy_log,
                        )
                        try:
                            internal_url = ""
                            if arm == "B7_claude_code_200t":
                                bridge = di.start_bridge(
                                    proxy_port,
                                    container_name=WIN_BRIDGE_CONTAINER,
                                    isolated_net=WIN_ISOLATED_NET,
                                    slot_count=0,
                                    slot_port_base=WIN_SLOT_PORT_BASE,
                                )
                                internal_url = bridge["internal_proxy_url"]
                                print(f"[{arm}] proxy=127.0.0.1:{proxy_port} bridge={WIN_BRIDGE_CONTAINER} -> {internal_url}", flush=True)
                            else:
                                print(f"[{arm}] proxy=127.0.0.1:{proxy_port} (DockerDeployment, thinking={thinking_mode}, temp=0.6)", flush=True)

                            def _gen_one(mod: dict[str, Any]) -> None:
                                if proxy_state.gateway_blocked.is_set():
                                    return
                                mi = mod["module_import"]
                                print(f"  START [{arm}] {mi} ...", flush=True)

                                def _call_once() -> tuple[str, dict[str, Any]]:
                                    if arm == "B7_claude_code_200t":
                                        return run_b7_claude_200t_win(
                                            mod,
                                            proxy_url=internal_url,
                                            proxy_token=proxy_token,
                                            model=ns.model,
                                            max_turns=ns.max_turns,
                                            timeout_sec=ns.timeout,
                                            cpus=ns.cpus,
                                            memory=ns.memory,
                                            raw_log_path=logs_dir / arm / f"{safe_mod_id(mi)}.jsonl",
                                        )
                                    return run_b5_sweagent_200t_win(
                                        mod,
                                        proxy_port=proxy_port,
                                        proxy_token=proxy_token,
                                        model=ns.model,
                                        call_limit=ns.max_turns,
                                        timeout_sec=ns.timeout,
                                        cpus=ns.cpus,
                                        memory=ns.memory,
                                        traj_out_dir=logs_dir / arm / "trajs",
                                    )

                                code, meta = _call_once()
                                retried = 0
                                if _is_infra_white_sheet(code, meta) and not proxy_state.gateway_blocked.is_set():
                                    print(f"  RETRY [{arm}] {mi} (infra white sheet, tok={meta.get('total_tokens')})", flush=True)
                                    first_meta = meta
                                    code, meta = _call_once()
                                    retried = 1
                                    meta["input_tokens"] = int(meta.get("input_tokens", 0)) + int(first_meta.get("input_tokens", 0))
                                    meta["output_tokens"] = int(meta.get("output_tokens", 0)) + int(first_meta.get("output_tokens", 0))
                                    meta["total_tokens"] = int(meta.get("total_tokens", 0)) + int(first_meta.get("total_tokens", 0))
                                    meta["api_calls"] = int(meta.get("api_calls", 0)) + int(first_meta.get("api_calls", 0))
                                if proxy_state.gateway_blocked.is_set() and _is_infra_white_sheet(code, meta):
                                    print(f"  SKIP-GATEWAY-BLOCKED [{arm}] {mi}: not checkpointing.", flush=True)
                                    return
                                meta["infra_retry_count"] = retried
                                meta["token_usage_complete"] = bool(meta.get("total_tokens", 0) > 0)
                                store.checkpoint(runs_dir, arm, mi, {arm: code or ""}, meta, freeze_id)
                                store.atomic_text(store.path_for(runs_dir, arm, mi, ".py"), code or "")
                                print(
                                    f"  GEN-DONE [{arm}] {mi}: rc={meta.get('rc')} to={meta.get('timed_out')} "
                                    f"calls={meta.get('api_calls')} tok={meta.get('total_tokens',0)//1000}k "
                                    f"chars={len(code or '')} wall={meta.get('gen_wall_sec')}s leak={meta.get('leakage_detected')}",
                                    flush=True,
                                )

                            with concurrent.futures.ThreadPoolExecutor(max_workers=ns.workers) as ex:
                                futs = [ex.submit(_gen_one, m) for m in pending_mods]
                                for fut in concurrent.futures.as_completed(futs):
                                    try:
                                        fut.result()
                                    except Exception as exc:
                                        print(f"  [GEN-ERROR] {arm}: {exc}", flush=True)
                        finally:
                            di.stop_bridge(WIN_BRIDGE_CONTAINER)
                            try:
                                srv.shutdown()
                                srv.server_close()
                            except Exception:
                                pass

                        pending_mods = [
                            m for m in mods
                            if not store.path_for(runs_dir, arm, m["module_import"], ".generated.json").is_file()
                        ]
                        if pending_mods and proxy_state.gateway_blocked.is_set():
                            attempt += 1
                            if attempt > ns.rc75_retries:
                                print(f"[{arm}] Gateway remained blocked after {ns.rc75_retries} retries.", flush=True)
                                return 75
                            print(f"[{arm}] Gateway blocked ({proxy_state.gateway_block_reason}). Sleeping 600s before retry {attempt}/{ns.rc75_retries}...", flush=True)
                            time.sleep(600)
                        else:
                            break

            # Grade this arm immediately after generation completes so partial results are visible right away
            errs = _grade_arm_batch(arm, mods, mutants_by_mod, runs_dir, freeze_id, ns.grade_workers)
            all_grade_errors.extend(errs)
            write_summary_and_seal(out_dir, runs_dir, list(ALL_ARMS), mods)

        if all_grade_errors:
            print(f"[FINISH WITH ERRORS] {len(all_grade_errors)} grading error(s):\n  " + "\n  ".join(all_grade_errors), flush=True)
            return 1
        print("[ALL DONE] 0 errors.", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
