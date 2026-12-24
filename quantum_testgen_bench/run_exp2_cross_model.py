#!/usr/bin/env python3
"""Standalone Cross-Model Supplemental Experiment Runner (`run_exp2_cross_model.py`).

Implements the exact experimental design specified in `exp2_unseen20_v2/cross_model_v1/design/`:
  - `README.md`, `modules.csv` (12 modules, 240 frozen mutants: 71 quantum, 169 classical),
    `tasks.csv` (336 planned tasks across 7 profiles x 12 modules x 4 arms), `source_sha256.txt`.
  - Multi-protocol client supporting `responses` (OpenAI Responses SSE/JSON),
    `chat_completions` (OpenAI Chat Completions), and `messages` (Anthropic Messages).
  - Strictly ZERO bytes modified in any sealed directory (`runs_deepseek/`, `rq5_qwen_eval/`,
    `sota_eval/`, `agent_*`, `ablation_pure_feedback/`, `real_bugs_eval_v1/`) or frozen source files.
  - NEVER reads `SEALED_RUNS/BASE`; every profile generates its own fresh `BASE` (`max_calls=8`)
    and branches 3 independent P3 arms (`QSemCov_NoObs_SameBudget`, `QSemCov_no_EqGate`,
    `QSemCov_Full`, each `max_calls=4`) strictly in the rotated `order` from `tasks.csv`.
  - Records full sanitized telemetry (zero keys or Authorization headers ever persisted),
    separating input/output/reasoning/cached tokens, actual billed totals vs full-method totals,
    and `QSemCov_Full` pre-gate vs post-gate candidate snapshots (`<module>.pre_gate.py`).
"""
from __future__ import annotations

import os

# Preserve proxy environment BEFORE importing run_exp2_eval (which strips proxy vars for CSU)
_SAVED_PROXY_ENV: dict[str, str | None] = {
    k: os.environ.get(k)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "NO_PROXY", "no_proxy")
}

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
import tomllib
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store
from equiv_fp_eval import CONFIRMED_TRANSFORMS
from fair_harness import (
    HIGH_LEVEL_QUANTUM_PRINCIPLES,
    compact_source_with_line_numbers,
    extract_module_api_skeleton,
    split_test_file_ast,
)
from qsemcov import run_qsemcov
from quprobe_v5 import SHARED_QUANTUM_TOOLBOX, extract_clean_imports_only, filter_equiv_stable_tests
from run_exp2_eval import (
    EQUIVALENCE_SAFE_ASSERTION_RULES,
    _compute_p3_equiv_fp,
    _extract_test_names,
    _generation_outage,
    _grade_checkpoint,
    _known_token_usage,
    format_qsemcov_obligations_for_prompt,
)
from run_g1_g2_g3_pilot import BUDGET_NOTE, SYS_MSG, _harvest_snippet, _strict_merge, sha256_file, sha256_str
from run_L4_qtestweaver import extract_uncovered_branch_targets, format_algebraic_context
from run_phase3_baselines import extract_python_code, load_env
from sandbox_runner import get_target_module_structure

# Restore original proxy environment for external providers
for _k, _v in _SAVED_PROXY_ENV.items():
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v

DEFAULT_EXP2_DIR = BENCH_DIR / "exp2_unseen20_v2"
DEFAULT_CM_DIR = DEFAULT_EXP2_DIR / "cross_model_v1"
ALL_ARMS = ["BASE", "QSemCov_NoObs_SameBudget", "QSemCov_no_EqGate", "QSemCov_Full"]
P3_ARMS = ["QSemCov_NoObs_SameBudget", "QSemCov_no_EqGate", "QSemCov_Full"]
KRAUS_MODULE = "qiskit.quantum_info.operators.channel.kraus"


# ---------------------------------------------------------------------------
# 1. Config Loading & Secret Sanitization
# ---------------------------------------------------------------------------

def _sanitize_text(text: str, secret: str) -> str:
    s = str(text or "")
    if secret and len(secret) >= 6:
        s = s.replace(secret, "***REDACTED***")
    s = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"',}]+", r"\1***REDACTED***", s)
    s = re.sub(r"\b(sk-|mk_)[A-Za-z0-9_\-]{10,}\b", r"\1***REDACTED***", s)
    return s


def load_profile_config(config_path: Path, profile_name: str) -> dict[str, Any]:
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    profiles = cfg.get("profiles") or {}
    if profile_name not in profiles:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {sorted(profiles.keys())}")
    prof = dict(profiles[profile_name])
    if not prof.get("enabled", True):
        raise ValueError(f"Profile '{profile_name}' is disabled in {config_path}")

    api_key = prof.get("api_key") or ""
    ref = prof.get("api_key_ref")
    if not api_key and ref:
        if ref == "csu_env":
            env = load_env(BENCH_DIR / ".env")
            api_key = env.get("OPENAI_API_KEY") or env.get("DEEPSEEK_API_KEY") or ""
        elif ref in profiles:
            api_key = profiles[ref].get("api_key") or ""
        else:
            raise ValueError(f"Unknown api_key_ref '{ref}' for profile '{profile_name}'")

    if not api_key:
        raise ValueError(f"No API key resolved for profile '{profile_name}'")

    base_url = str(prof["base_url"]).rstrip("/")
    path = str(prof.get("path") or "/chat/completions")
    if not path.startswith("/"):
        path = "/" + path
    endpoint_url = base_url + path

    return {
        "profile": profile_name,
        "family": str(prof.get("family") or profile_name),
        "model": str(prof["model"]),
        "requested_model_version": prof.get("requested_model_version"),
        "base_url": base_url,
        "path": path,
        "endpoint_url": endpoint_url,
        "protocol": str(prof.get("protocol") or "chat_completions"),
        "auth": str(prof.get("auth") or "bearer"),
        "api_key": api_key,
        "headers": dict(prof.get("headers") or {}),
        "reasoning_effort": prof.get("reasoning_effort"),
        "model_catalog_url": prof.get("model_catalog_url"),
    }


def _build_url_opener(url: str) -> urllib.request.OpenerDirector:
    if "csu.edu.cn" in url.lower():
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


# ---------------------------------------------------------------------------
# 2. Multi-Protocol Budgeted LLM Client (Responses / Chat Completions / Messages)
# ---------------------------------------------------------------------------

class MultiProtocolLLMClient:
    """Thread-safe per-run LLM client supporting `responses`, `chat_completions`, and `messages`.

    Zero external SDK dependency, zero secrets persisted in telemetry, exact token separation
    (input_tokens, output_tokens, reasoning_tokens, cached_tokens) without double counting.
    """

    def __init__(
        self,
        profile_cfg: dict[str, Any],
        max_calls: int,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int | None = 16384,
        pacing_sec: float = 0.5,
    ):
        self.profile = profile_cfg["profile"]
        self.family = profile_cfg["family"]
        self.protocol = profile_cfg["protocol"]
        self.endpoint_url = profile_cfg["endpoint_url"]
        self.base_url = profile_cfg["base_url"]
        self.model = profile_cfg["model"]
        self._api_key = profile_cfg["api_key"]
        self.extra_headers = dict(profile_cfg.get("headers") or {})
        self.reasoning_effort = profile_cfg.get("reasoning_effort")
        self.max_calls = max_calls
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.pacing_sec = pacing_sec

        self.calls_used = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.cache_write_tokens = 0
        self.length_truncations = 0
        self.returned_models: set[str] = set()
        self.system_fingerprints: set[str] = set()
        self.finish_reasons: list[str] = []
        self.temperature_echoes: set[str] = set()
        self.reasoning_echoes: list[dict[str, Any]] = []
        self.wall_sec = 0.0
        self.error_count = 0
        self.errors: list[str] = []
        self.call_records: list[dict[str, Any]] = []

        self._stream_supported = True
        self._send_temperature = True
        self._send_seed = (self.protocol == "chat_completions")
        self._opener = _build_url_opener(self.endpoint_url)

    def remaining(self) -> int:
        return max(0, self.max_calls - self.calls_used)

    def _request_headers(self) -> dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "User-Agent": "quantum-testgen-eval/1.0",
        }
        if self.protocol == "messages" and "x-api-key" in {k.lower() for k in self.extra_headers}:
            pass
        else:
            h["Authorization"] = f"Bearer {self._api_key}"
        h.update(self.extra_headers)
        return h

    # --- Responses API (`protocol == "responses"`) ---

    def _build_responses_body(self, messages: list[dict[str, str]], eff_max_tokens: int) -> dict[str, Any]:
        sys_parts: list[str] = []
        input_items: list[dict[str, str]] = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "system":
                sys_parts.append(content)
            else:
                input_items.append({"role": role, "content": content})
        body: dict[str, Any] = {
            "model": self.model,
            "input": input_items if len(input_items) > 1 else (input_items[0]["content"] if input_items else ""),
            "stream": True,
            "store": False,
            "tools": [],
        }
        if sys_parts:
            body["instructions"] = "\n\n".join(sys_parts)
        if self._send_temperature:
            body["temperature"] = self.temperature
        if eff_max_tokens:
            body["max_output_tokens"] = eff_max_tokens
        if self.reasoning_effort:
            body["reasoning"] = {"effort": str(self.reasoning_effort)}
        return body

    @staticmethod
    def _parse_responses_stream(resp) -> dict[str, Any]:
        deltas: list[str] = []
        final_resp: dict[str, Any] | None = None
        event_error: str | None = None
        raw_non_sse: list[str] = []

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith("event:"):
                continue
            if line.startswith("data:"):
                ps = line[5:].strip()
                if ps == "[DONE]":
                    break
                try:
                    ev = json.loads(ps)
                except Exception:
                    continue
                etype = ev.get("type", "")
                if etype == "response.output_text.delta" and ev.get("delta"):
                    deltas.append(str(ev["delta"]))
                elif etype in ("response.completed", "response.incomplete", "response.failed") and isinstance(ev.get("response"), dict):
                    final_resp = ev["response"]
                elif etype == "error":
                    event_error = json.dumps(ev, ensure_ascii=False)[:300]
            else:
                raw_non_sse.append(line)

        if final_resp is None and not deltas and raw_non_sse:
            final_resp = json.loads("".join(raw_non_sse))

        text = "".join(deltas)
        if not text and isinstance(final_resp, dict):
            parts: list[str] = []
            for item in (final_resp.get("output") or []):
                if isinstance(item, dict) and item.get("type") == "message":
                    for c in (item.get("content") or []):
                        if isinstance(c, dict) and c.get("text"):
                            parts.append(str(c["text"]))
            text = "".join(parts)

        usage = (final_resp.get("usage") or {}) if isinstance(final_resp, dict) else {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        in_det = usage.get("input_tokens_details") or {}
        out_det = usage.get("output_tokens_details") or {}
        cached_tok = int(in_det.get("cached_tokens") or 0)
        cache_write_tok = int(in_det.get("cache_write_tokens") or 0)
        reas_tok = int(out_det.get("reasoning_tokens") or 0)

        status = (final_resp.get("status") if isinstance(final_resp, dict) else None) or ("error" if event_error else "unknown")
        inc_det = final_resp.get("incomplete_details") if isinstance(final_resp, dict) else None
        inc_reason = (inc_det.get("reason") if isinstance(inc_det, dict) else None) or ""
        finish_reason = f"{status}:{inc_reason}" if inc_reason else str(status)
        if event_error or status == "failed":
            err_obj = (final_resp.get("error") if isinstance(final_resp, dict) else None) or event_error
            raise RuntimeError(f"Responses API failed: {str(err_obj)[:240]}")

        return {
            "text": text,
            "model": final_resp.get("model") if isinstance(final_resp, dict) else None,
            "fingerprint": None,
            "finish_reason": finish_reason,
            "truncated": (status == "incomplete" and inc_reason == "max_output_tokens"),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "cached_tokens": cached_tok,
            "cache_write_tokens": cache_write_tok,
            "temperature_echo": final_resp.get("temperature") if isinstance(final_resp, dict) else None,
            "reasoning_echo": final_resp.get("reasoning") if isinstance(final_resp, dict) else None,
        }

    # --- Chat Completions API (`protocol == "chat_completions"`) ---

    def _build_chat_body(self, messages: list[dict[str, str]], eff_max_tokens: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": eff_max_tokens,
        }
        if self._send_temperature:
            body["temperature"] = self.temperature
        if self._send_seed:
            body["seed"] = self.seed
        if "csu.edu.cn" in self.endpoint_url.lower():
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self._stream_supported:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return body

    @staticmethod
    def _parse_chat_response(resp, streamed: bool) -> dict[str, Any]:
        if streamed:
            content_parts: list[str] = []
            model = None
            fingerprint = None
            finish_reason = None
            usage: dict[str, Any] = {}
            raw_non_sse: list[str] = []
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    ps = line[5:].strip()
                    if ps == "[DONE]":
                        break
                    try:
                        chunk = json.loads(ps)
                    except Exception:
                        continue
                    if chunk.get("model"):
                        model = chunk["model"]
                    if chunk.get("system_fingerprint"):
                        fingerprint = chunk["system_fingerprint"]
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        ch = choices[0]
                        if ch.get("finish_reason"):
                            finish_reason = ch["finish_reason"]
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
                else:
                    raw_non_sse.append(line)
            if not content_parts and raw_non_sse:
                data = json.loads("".join(raw_non_sse))
                streamed = False
            else:
                text = "".join(content_parts)
                data = {"model": model, "system_fingerprint": fingerprint, "usage": usage, "_text": text, "_fr": finish_reason}
        else:
            data = json.loads(resp.read().decode("utf-8"))

        if "_text" in data:
            text = data["_text"]
            fr = data.get("_fr") or "unknown"
        else:
            ch = (data.get("choices") or [{}])[0]
            text = ((ch.get("message") or {}).get("content") or "")
            fr = ch.get("finish_reason") or "unknown"
        usage = data.get("usage") or {}
        p_det = usage.get("prompt_tokens_details") or {}
        c_det = usage.get("completion_tokens_details") or {}
        return {
            "text": text,
            "model": data.get("model"),
            "fingerprint": data.get("system_fingerprint"),
            "finish_reason": str(fr),
            "truncated": (fr == "length"),
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": int(c_det.get("reasoning_tokens") or 0),
            "cached_tokens": int(p_det.get("cached_tokens") or 0),
            "cache_write_tokens": 0,
            "temperature_echo": None,
            "reasoning_echo": None,
        }

    # --- Anthropic Messages API (`protocol == "messages"`) ---

    def _build_messages_body(self, messages: list[dict[str, str]], eff_max_tokens: int) -> dict[str, Any]:
        sys_parts: list[str] = []
        msgs: list[dict[str, str]] = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "system":
                sys_parts.append(content)
            else:
                msgs.append({"role": role, "content": content})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "max_tokens": eff_max_tokens,
        }
        if sys_parts:
            body["system"] = "\n\n".join(sys_parts)
        if self._send_temperature:
            body["temperature"] = self.temperature
        return body

    @staticmethod
    def _parse_messages_response(resp) -> dict[str, Any]:
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        parts = [c.get("text", "") for c in (data.get("content") or []) if isinstance(c, dict) and c.get("type") == "text"]
        usage = data.get("usage") or {}
        stop_reason = str(data.get("stop_reason") or "unknown")
        in_base = int(usage.get("input_tokens") or 0)
        c_read = int(usage.get("cache_read_input_tokens") or 0)
        c_create = int(usage.get("cache_creation_input_tokens") or 0)
        return {
            "text": "".join(parts),
            "model": data.get("model"),
            "fingerprint": None,
            "finish_reason": stop_reason,
            "truncated": (stop_reason == "max_tokens"),
            "input_tokens": in_base + c_read + c_create,
            "output_tokens": int(usage.get("output_tokens") or 0),
            "reasoning_tokens": 0,
            "cached_tokens": c_read,
            "cache_write_tokens": c_create,
            "temperature_echo": None,
            "reasoning_echo": None,
        }

    # --- Unified chat() ---

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        if self.calls_used >= self.max_calls:
            return ""
        self.calls_used += 1
        eff_max = max_tokens if max_tokens is not None else (self.max_tokens if self.max_tokens is not None else 16384)
        last_err = None
        count_504 = 0

        for attempt in range(5):
            if attempt > 0:
                time.sleep(min(25, 2 ** attempt))

            if self.protocol == "responses":
                body = self._build_responses_body(messages, eff_max)
            elif self.protocol == "messages":
                body = self._build_messages_body(messages, eff_max)
            else:
                body = self._build_chat_body(messages, eff_max)

            payload = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(self.endpoint_url, data=payload, headers=self._request_headers(), method="POST")
            t0 = time.perf_counter()
            try:
                with self._opener.open(req, timeout=600) as resp:
                    if self.protocol == "responses":
                        parsed = self._parse_responses_stream(resp)
                    elif self.protocol == "messages":
                        parsed = self._parse_messages_response(resp)
                    else:
                        parsed = self._parse_chat_response(resp, bool(body.get("stream")))
                dt = round(time.perf_counter() - t0, 2)
                self.wall_sec += dt

                if parsed.get("model"):
                    self.returned_models.add(str(parsed["model"]))
                if parsed.get("fingerprint"):
                    self.system_fingerprints.add(str(parsed["fingerprint"]))
                if parsed.get("temperature_echo") is not None:
                    self.temperature_echoes.add(str(parsed["temperature_echo"]))
                if isinstance(parsed.get("reasoning_echo"), dict):
                    self.reasoning_echoes.append(parsed["reasoning_echo"])

                self.prompt_tokens += int(parsed["input_tokens"])
                self.completion_tokens += int(parsed["output_tokens"])
                self.reasoning_tokens += int(parsed["reasoning_tokens"])
                self.cached_tokens += int(parsed["cached_tokens"])
                self.cache_write_tokens += int(parsed["cache_write_tokens"])
                if parsed.get("truncated"):
                    self.length_truncations += 1
                self.finish_reasons.append(str(parsed["finish_reason"]))

                self.call_records.append({
                    "call_idx": self.calls_used,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "returned_model": parsed.get("model"),
                    "finish_reason": parsed["finish_reason"],
                    "truncated": bool(parsed.get("truncated")),
                    "input_tokens": int(parsed["input_tokens"]),
                    "output_tokens": int(parsed["output_tokens"]),
                    "reasoning_tokens": int(parsed["reasoning_tokens"]),
                    "cached_tokens": int(parsed["cached_tokens"]),
                    "cache_write_tokens": int(parsed["cache_write_tokens"]),
                    "temperature_echo": parsed.get("temperature_echo"),
                    "reasoning_echo": parsed.get("reasoning_echo"),
                    "wall_sec": dt,
                    "retries": attempt,
                })
                if self.pacing_sec > 0:
                    time.sleep(self.pacing_sec)
                return (parsed["text"] or "").strip()

            except urllib.error.HTTPError as e:
                body_err = _sanitize_text(e.read().decode("utf-8", errors="replace")[:300], self._api_key)
                last_err = f"HTTP {e.code}: {body_err}"
                if e.code in (400, 422):
                    low_err = body_err.lower()
                    if self.protocol == "chat_completions" and body.get("stream"):
                        self._stream_supported = False
                        continue
                    if self._send_seed and "seed" in low_err:
                        self._send_seed = False
                        continue
                    if self._send_temperature and "temperature" in low_err:
                        self._send_temperature = False
                        continue
                if e.code == 504:
                    count_504 += 1
                    if count_504 >= 2:
                        break
                if e.code == 429:
                    time.sleep(6 * (attempt + 1))
            except Exception as e:
                last_err = _sanitize_text(str(e), self._api_key)

        self.error_count += 1
        err_s = _sanitize_text(str(last_err), self._api_key)[:260]
        self.errors.append(err_s)
        print(f"    [LLM ERROR] ({self.profile}/{self.model}) {err_s}", flush=True)
        return ""

    def stats(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "family": self.family,
            "protocol": self.protocol,
            "endpoint_url": self.endpoint_url,
            "requested_model": self.model,
            "returned_models": sorted(self.returned_models),
            "system_fingerprints": sorted(self.system_fingerprints),
            "calls_used": self.calls_used,
            "max_calls": self.max_calls,
            "temperature_requested": self.temperature if self._send_temperature else None,
            "temperature_echoes": sorted(self.temperature_echoes),
            "seed_requested": self.seed if self._send_seed else None,
            "reasoning_effort_requested": self.reasoning_effort,
            "reasoning_echo_sample": self.reasoning_echoes[-1] if self.reasoning_echoes else None,
            "finish_reasons": list(self.finish_reasons),
            "length_truncations": self.length_truncations,
            "input_tokens": self.prompt_tokens,
            "output_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "llm_wall_sec": round(self.wall_sec, 2),
            "llm_error_count": self.error_count,
            "llm_errors": list(self.errors),
            "call_records": list(self.call_records),
        }


# ---------------------------------------------------------------------------
# 3. Exact Protocol-Faithful BASE / NoObs / NoGate / Full Generators
# ---------------------------------------------------------------------------

def _generate_base_cm(
    mod_info: dict[str, Any],
    profile_cfg: dict[str, Any],
    base_budget: int = 8,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)
    api_skeleton = extract_module_api_skeleton(src, max_chars=2600)
    mod_struct = get_target_module_structure(target_file)
    all_exec = set(mod_struct["executable_lines"])
    all_branch_lines = set(mod_struct.get("branch_header_lines", []))

    print(
        f"  [RUN] {profile_cfg['profile']:10s} | {'BASE':24s} | [{mod_info['framework']:9s}] {mi} "
        f"(L={mod_info['exec_lines']}, B={mod_info['branch_headers']}, cap={base_budget}) ...",
        flush=True,
    )
    llm = MultiProtocolLLMClient(profile_cfg, max_calls=base_budget, temperature=0.0, seed=42)
    accepted_snippets: list[str] = []
    covered_so_far: set[int] = set()
    fp_cache: dict[str, list[dict]] = {}
    exc_cache: dict[str, list[dict]] = {}
    t0 = time.perf_counter()

    # Phase 1: Seed (up to 3 calls)
    seed_msgs = [
        {"role": "system", "content": SYS_MSG},
        {"role": "user", "content": (
            f"Write a thorough, standalone pytest unit test suite for `{mi}`.\n"
            f"Cover all major public functions, classes, and branches with strong quantitative assertions.\n"
            f"Always import from `{mi}`.\n"
            f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
        )},
    ]
    for _ in range(3):
        if llm.remaining() <= 0:
            break
        reply = llm.chat(seed_msgs)
        code = extract_python_code(reply)
        if not code:
            break
        ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
            code, mi, target_file, target_py,
            accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
        )
        if ok:
            break
        if failed_blks and accepted_snippets:
            alg_ctx = format_algebraic_context(fp_cache, exc_cache)
            err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:5])
            fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:5])
            seed_msgs = [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": (
                    f"The passing tests for `{mi}` were saved. Repair ONLY the failing test function(s) below.\n\n"
                    f"{alg_ctx}\n\nErrors:\n{err_txt}\n\n```python\n{fail_src}\n```"
                )},
            ]
        else:
            seed_msgs.append({"role": "assistant", "content": reply})
            alg_ctx = format_algebraic_context(fp_cache, exc_cache)
            if fc.get("rejected_runtime_d"):
                seed_msgs.append({"role": "user", "content": (
                    f"Execution exceeded the per-snippet wall-time budget (wall={res.wall_time_sec:.1f}s).\n"
                    "Reduce problem sizes (small qubit/Hilbert dimensions) and keep tests fast, then return the complete corrected pytest file."
                )})
            else:
                seed_msgs.append({"role": "user", "content": (
                    f"Execution failed (verdict={res.verdict}). Error:\n{res.error_excerpt}\n{alg_ctx}\n"
                    "Fix the failing tests and return the complete corrected pytest file."
                )})

    # Phase 2: Branch Coverage Expansion (remaining of base_budget)
    skipped_lines: set[int] = set()
    while llm.remaining() > 0:
        cov_pct = 100.0 * len(covered_so_far & all_exec) / max(len(all_exec), 1)
        if cov_pct >= 97.0:
            break
        targets = extract_uncovered_branch_targets(target_file, src, covered_so_far | skipped_lines, max_targets=6)
        if not targets:
            break
        batch = targets[:3]
        seg_chunks = []
        for t in batch:
            miss_br = sorted(set(t["missing"]) & all_branch_lines)
            br_note = f", uncovered branch headers: {miss_br[:15]}" if miss_br else ""
            seg_chunks.append(
                f"### Uncovered `{t['name']}` (missing lines: {t['missing'][:30]}{br_note})\n"
                f"```python\n{t['code'][:3000]}\n```"
            )
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)
        working_preamble = ""
        if accepted_snippets:
            p0, _ = split_test_file_ast(accepted_snippets[0])
            if p0.strip():
                working_preamble = f"Verified working imports:\n```python\n{p0[:1200]}\n```\n\n"
        exp_msgs = [
            {"role": "system", "content": SYS_MSG},
            {"role": "user", "content": (
                f"Target module: `{mi}` (current valid line coverage: {cov_pct:.1f}%).\n"
                f"API skeleton:\n```python\n{api_skeleton}\n```\n\n"
                f"{working_preamble}{alg_ctx}\n\n"
                f"Write standalone pytest functions covering the missing lines/branches below.\n"
                f"{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n" + "\n\n".join(seg_chunks)
            )},
        ]
        batch_gained = False
        for att in range(2):
            if llm.remaining() <= 0:
                break
            reply = llm.chat(exp_msgs)
            code = extract_python_code(reply)
            if not code:
                break
            prev_n = len(covered_so_far)
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=True,
            )
            if len(covered_so_far) > prev_n:
                batch_gained = True
            if ok:
                break
            if att == 0:
                exp_msgs.append({"role": "assistant", "content": reply})
                if fc.get("rejected_runtime_d"):
                    exp_msgs.append({"role": "user", "content": f"Exceeded per-snippet wall-time budget (wall={res.wall_time_sec:.1f}s). Keep inputs compact and fast, then output ONLY ```python ... ```."})
                elif res.verdict == "VALID_PASS":
                    exp_msgs.append({"role": "user", "content": "Passed but covered 0 NEW lines. Adjust inputs to hit the uncovered branches."})
                else:
                    exp_msgs.append({"role": "user", "content": f"Failed ({res.verdict}):\n{res.error_excerpt}\nFix and output ONLY ```python ... ```."})
        if not batch_gained:
            for t in batch:
                skipped_lines.update(t["missing"])

    base_code = _strict_merge(accepted_snippets, target_file, target_py)
    gen_wall = round(time.perf_counter() - t0, 2)
    st_llm = llm.stats()
    meta = {
        "profile": profile_cfg["profile"],
        "family": profile_cfg["family"],
        "protocol": profile_cfg["protocol"],
        "endpoint_url": profile_cfg["endpoint_url"],
        "requested_model": profile_cfg["model"],
        "api_calls": llm.calls_used,
        "max_calls": base_budget,
        "input_tokens": llm.prompt_tokens,
        "output_tokens": llm.completion_tokens,
        "reasoning_tokens": llm.reasoning_tokens,
        "cached_tokens": llm.cached_tokens,
        "cache_write_tokens": llm.cache_write_tokens,
        "total_tokens": llm.prompt_tokens + llm.completion_tokens,
        "base_tokens": llm.prompt_tokens + llm.completion_tokens,
        "p3_tokens": 0,
        "p3_input_tokens": 0,
        "p3_output_tokens": 0,
        "p3_reasoning_tokens": 0,
        "p3_cached_tokens": 0,
        "llm_error_count": llm.error_count,
        "llm_errors": list(llm.errors),
        "length_truncations": llm.length_truncations,
        "finish_reasons": list(llm.finish_reasons),
        "temperature_echoes": st_llm["temperature_echoes"],
        "reasoning_echo_sample": st_llm["reasoning_echo_sample"],
        "call_records": st_llm["call_records"],
        "gen_wall_sec": gen_wall,
        "base_wall_sec": gen_wall,
        "p3_wall_sec": 0.0,
        "diag_probe_wall_sec": 0.0,
        "returned_models": st_llm["returned_models"],
    }
    state = {
        "module_import": mi,
        "base_code": base_code,
        "base_test_names": sorted(_extract_test_names(base_code)),
        "accepted_snippets": accepted_snippets,
        "covered_lines": sorted(covered_so_far),
        "fp_cache": fp_cache,
        "exc_cache": exc_cache,
        "base_meta": meta,
    }
    return base_code, meta, state


def _run_p3_branch_cm(
    arm: str,
    mod_info: dict[str, Any],
    base_state: dict[str, Any],
    profile_cfg: dict[str, Any],
    p3_budget: int = 4,
) -> tuple[str, dict[str, Any], str | None]:
    """Unified exact twin of `QSemCov_NoObs_SameBudget`, `QSemCov_no_EqGate`, and `QSemCov_Full`.

    Returns `(final_code, meta, pre_gate_code_or_none)`.
    """
    enable_qsemcov = (arm != "QSemCov_NoObs_SameBudget")
    enable_equiv_gate = (arm != "QSemCov_no_EqGate")

    mi = mod_info["module_import"]
    target_file = Path(mod_info["module_path"])
    target_py = Path(mod_info["target_python"])
    src = target_file.read_text(encoding="utf-8", errors="replace")
    compact_full_src = compact_source_with_line_numbers(src, max_lines=1000)

    # Fresh deep copy of shared BASE state — strictly zero cross-branch leakage
    accepted_snippets = list(base_state["accepted_snippets"])
    pre_gate_snippets = list(base_state["accepted_snippets"]) if arm == "QSemCov_Full" else None
    covered_so_far = set(base_state["covered_lines"])
    fp_cache = json.loads(json.dumps(base_state["fp_cache"]))
    exc_cache = json.loads(json.dumps(base_state["exc_cache"]))
    base_cov_pct = float(base_state.get("base_cov_pct", 0.0))

    working_preamble = ""
    if accepted_snippets:
        imp_only = extract_clean_imports_only(accepted_snippets[0], max_chars=900)
        if imp_only.strip():
            working_preamble = f"Verified working imports from base suite:\n```python\n{imp_only}\n```\n\n"

    llm = MultiProtocolLLMClient(profile_cfg, max_calls=p3_budget, temperature=0.0, seed=42)
    t0 = time.perf_counter()
    diag_wall_sec = 0.0
    sem_logs: list[dict[str, Any]] = []
    initial_sem: dict[str, Any] = {}
    fp_agg = {"cand_passed_fns": 0, "cand_failed_fns": 0, "cand_total_fns": 0, "accepted_fns": 0, "rejected_runtime_d": 0}
    round_logs: list[dict[str, Any]] = []
    eqgate_audit: list[dict[str, Any]] = []

    def _measure_sem(tag: str) -> dict[str, Any]:
        nonlocal diag_wall_sec
        if not enable_qsemcov:
            return {}
        mcode = _strict_merge(accepted_snippets, target_file, target_py)
        if not mcode:
            return {}
        t_s = time.perf_counter()
        sem = run_qsemcov(mcode, mi, target_file, target_py, timeout_sec=120)
        diag_wall_sec += time.perf_counter() - t_s
        sem_logs.append({
            "tag": tag,
            "wall_sec": sem.get("wall_sec", 0.0),
            "error": sem.get("error", ""),
            "qsemcov_pct": sem.get("qsemcov_pct"),
            "aic_satisfied": sem.get("aic_satisfied", 0),
            "aic_total": sem.get("aic_total", 0),
            "aic_collapsed": sem.get("aic_collapsed", 0),
            "tds_keys_hit": sem.get("tds_keys_hit", 0),
            "tds_keys_total": sem.get("tds_keys_total", 0),
            "pcv_satisfied": sem.get("pcv_satisfied", 0),
            "pcv_total": sem.get("pcv_total", 0),
            "pcv_collapsed": sem.get("pcv_collapsed", 0),
        })
        return sem

    def _has_priority_gaps(sem: dict[str, Any]) -> bool:
        if not sem or sem.get("error"):
            return False
        g = sem.get("gaps") or {}
        return bool(g.get("aic_collapsed") or g.get("pcv_collapsed") or g.get("tds_starved"))

    def _run_round(tag: str, r_idx: int, prompt_body: str, max_att: int = 2) -> None:
        nonlocal diag_wall_sec
        if llm.remaining() <= 0:
            return
        msgs = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": prompt_body}]
        for att in range(max_att):
            if llm.remaining() <= 0:
                break
            prev_n_snips = len(accepted_snippets)
            reply = llm.chat(msgs)
            code = extract_python_code(reply)
            if not code:
                break
            ok, res, failed_info, failed_blks, preamble_src, fc = _harvest_snippet(
                code, mi, target_file, target_py,
                accepted_snippets, covered_so_far, fp_cache, exc_cache, require_cov_gain=False,
            )
            for k in fp_agg:
                fp_agg[k] += fc[k]

            equiv_rejected: list[dict[str, str]] = []
            gate_meta: dict[str, Any] = {"status": "DISABLED" if not enable_equiv_gate else "NOT_RUN", "triggered_count": 0}
            just_accepted_snip = accepted_snippets[-1] if len(accepted_snippets) > prev_n_snips else ""
            if just_accepted_snip and pre_gate_snippets is not None:
                pre_gate_snippets.append(just_accepted_snip)

            if just_accepted_snip and enable_equiv_gate:
                pre_names = sorted(_extract_test_names(just_accepted_snip))
                t_g = time.perf_counter()
                kept_snip, equiv_rejected, gate_meta = filter_equiv_stable_tests(
                    just_accepted_snip, mi, target_py, return_status=True
                )
                diag_wall_sec += time.perf_counter() - t_g
                kept_names = sorted(_extract_test_names(kept_snip)) if kept_snip.strip() else []
                eqgate_audit.append({
                    "tag": tag,
                    "attempt": att + 1,
                    "gate_status": gate_meta.get("status"),
                    "triggered_count": gate_meta.get("triggered_count", 0),
                    "pre_gate_test_count": len(pre_names),
                    "kept_test_count": len(kept_names),
                    "rejected_count": len(equiv_rejected),
                    "pre_gate_tests": pre_names,
                    "kept_tests": kept_names,
                    "rejected": [{"name": r["name"], "transform": r["transform"]} for r in equiv_rejected],
                })
                if equiv_rejected:
                    if kept_snip.strip():
                        accepted_snippets[-1] = kept_snip
                    else:
                        accepted_snippets.pop()
                    ok = False
                    for rj in equiv_rejected:
                        failed_info.append({
                            "name": rj["name"],
                            "excerpt": (
                                f"EQUIVALENCE_FRAGILE ({rj['transform']}): failed under documented contract equivalence! "
                                f"Keep all inputs & branches intact — replace raw vector/matrix equality with projector "
                                f"`np.outer(v, np.conj(v))`, subspace projector `V @ V.conj().T`, normalized HS overlap "
                                f"`abs(np.trace(U_ref.conj().T @ U))/d == 1.0`, or `Choi(res).data`."
                            ),
                        })
                        failed_blks.append((rj["name"], rj["source"]))

            sem_after: dict[str, Any] = {}
            rem_block = ""
            continue_pass = False
            if enable_qsemcov:
                if att + 1 < max_att and llm.remaining() > 0 and len(accepted_snippets) > prev_n_snips:
                    sem_after = _measure_sem(f"{tag}_att{att+1}_post")
                    if _has_priority_gaps(sem_after):
                        mcode_now = _strict_merge(accepted_snippets, target_file, target_py)
                        rem_block = format_qsemcov_obligations_for_prompt(sem_after, test_code=mcode_now, max_items=12)
            else:
                continue_pass = (att + 1 < max_att and llm.remaining() > 0 and len(accepted_snippets) > prev_n_snips)

            round_logs.append({
                "tag": tag,
                "attempt": att + 1,
                "verdict": res.verdict,
                "wall_sec": res.wall_time_sec,
                "equiv_gate_status": gate_meta.get("status"),
                "equiv_gate_rejected": [r["name"] for r in equiv_rejected],
                "qsemcov_after_pct": sem_after.get("qsemcov_pct") if sem_after else None,
                "continued_after_pass": bool(ok and (bool(rem_block) or continue_pass)),
                **fc,
            })

            if ok and not rem_block and not continue_pass:
                break

            if att + 1 < max_att and llm.remaining() > 0:
                alg_ctx = format_algebraic_context(fp_cache, exc_cache)
                if failed_blks:
                    err_txt = "\n".join(f"- {f['name']}: {f['excerpt']}" for f in failed_info[:6])
                    fail_src = (preamble_src + "\n\n" if preamble_src else "") + "\n\n".join(b for _, b in failed_blks[:6])
                    extra_sem = (
                        f"\n\nIn addition to repairing the tests below, close these STILL-UNSATISFIED white-box Q-SemCov obligations:\n{rem_block}\n"
                        if rem_block else ""
                    )
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"The passing tests were saved. Repair ONLY the failing/rejected test(s) below for `{mi}` "
                            f"(preserve inputs & branch coverage; follow contract-safe assertion rules):"
                            f"{extra_sem}\n\n{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
                            f"{working_preamble}{alg_ctx}\nErrors / Gate Rejections:\n{err_txt}\n```python\n{fail_src}\n```"
                        )},
                    ]
                elif rem_block:
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"Your Round {r_idx} Attempt 1 tests for `{mi}` PASSED and were saved! "
                            f"HOWEVER, white-box `Q-SemCov` re-instrumentation shows these semantic obligations are STILL UNSATISFIED:\n\n"
                            f"{rem_block}\n\n"
                            f"Write NEW standalone pytest functions (`def test_qsc_r{r_idx}_close_*`) specifically closing EVERY remaining "
                            f"`[AIC-COLLAPSED]`, `[PCV-COLLAPSED]`, and `[TDS-UNEXERCISED-KEYS]` obligation above with general complex, "
                            f"non-Hermitian, non-self-inverse, or non-trivial phase inputs AND exact quantitative (contract-safe) assertions!\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n{working_preamble}{alg_ctx}\n{BUDGET_NOTE}\n"
                            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
                        )},
                    ]
                elif continue_pass:
                    msgs = [
                        {"role": "system", "content": SYS_MSG},
                        {"role": "user", "content": (
                            f"Your Round {r_idx} Attempt 1 tests for `{mi}` PASSED and were saved! "
                            f"Now continue hardening `{mi}` by writing NEW standalone pytest functions "
                            f"(`def test_qsc_noobs_r{r_idx}_close_*`) that target any remaining algebraic identity collapses "
                            f"(`.conj()/.dag()/.inverse()/.T` on complex, non-Hermitian, non-self-inverse inputs), "
                            f"unexercised dispatch/lookup table keys, non-trivial complex/fractional phases, "
                            f"and shallow shape-only assertions — using exact quantitative (contract-safe) assertions!\n"
                            f"{EQUIVALENCE_SAFE_ASSERTION_RULES}\n{working_preamble}{alg_ctx}\n{BUDGET_NOTE}\n"
                            f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
                        )},
                    ]
                else:
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": f"Failed ({res.verdict}, wall={res.wall_time_sec:.1f}s):\n{res.error_excerpt}\nFix and return ONLY ```python ... ```."})

    for r_idx in (1, 2):
        if llm.remaining() <= 0:
            break
        sem_now = _measure_sem(f"R{r_idx}_pre") if enable_qsemcov else {}
        if r_idx == 1 and enable_qsemcov:
            initial_sem = sem_now
        cur_merged = _strict_merge(accepted_snippets, target_file, target_py) if enable_qsemcov else ""
        sem_block = format_qsemcov_obligations_for_prompt(sem_now, test_code=cur_merged, max_items=16) if enable_qsemcov else ""
        alg_ctx = format_algebraic_context(fp_cache, exc_cache)

        uncov_note = ""
        if r_idx == 2:
            uncov_targets = extract_uncovered_branch_targets(target_file, src, covered_so_far, max_targets=3)
            if uncov_targets:
                u_lines = [f"- `{t['name']}` missing lines: {t['missing'][:20]}" for t in uncov_targets]
                uncov_note = "Remaining uncovered branches:\n" + "\n".join(u_lines) + "\n\n"

        if enable_qsemcov:
            sem_section = (sem_block + "\n\n") if sem_block else ""
            if r_idx == 1:
                focus = (
                    "Round 1/2 Focus (Priority-1 White-Box `Q-SemCov` Obligations + Full-Module Quantum Hardening):\n"
                    "- Write comprehensive standalone pytest functions (`def test_qsc_r1_*`).\n"
                    "- **PRIORITY 1**: Directly satisfy EVERY `[AIC-COLLAPSED]`, `[PCV-COLLAPSED]`, `[TDS-UNEXERCISED-KEYS]`, "
                    "and `[SHALLOW-ORACLE-API]` obligation listed above! Specifically:\n"
                    "    * For `[AIC-COLLAPSED]` (`.conj()/.dag()/.inverse()/.T` collapsed to identity): construct general complex, "
                    "non-Hermitian, non-symmetric, or non-self-inverse (e.g. S/T/non-Clifford/asymmetric 2-qubit) inputs so the operation "
                    "strictly changes the object, and assert exact quantitative outputs (NOT just shape/type/norm)!\n"
                    "    * For `[TDS-UNEXERCISED-KEYS]`: invoke the public API on EVERY listed unexercised key and assert its exact "
                    "matrix/phase/gate semantics (e.g., exact complex phase, exact unitary matrix or gate action)!\n"
                    "    * For `[PCV-COLLAPSED]`: supply fractional/complex/higher-dimensional parameters producing nonzero imaginary phase, "
                    "and assert the exact real & imaginary components (or phase-sensitive observables)!\n"
                    "- **PRIORITY 2 (Full-Module Breadth)**: Also systematically harden the remaining public functions/classes across the "
                    "module using `[I1]–[I6]` paired with `[O1]–[O3]`, strictly obeying the contract-safe equivalence rules below."
                )
            else:
                focus = (
                    "Round 2/2 Focus (Close Remaining `Q-SemCov` Gaps + Strong Quantitative/Differential & Boundary Hardening):\n"
                    "- Write comprehensive standalone pytest functions (`def test_qsc_r2_*`).\n"
                    "- **PRIORITY 1**: Close any remaining `[AIC-COLLAPSED]`, `[PCV-COLLAPSED]`, `[TDS-UNEXERCISED-KEYS]`, or "
                    "`[SHALLOW-ORACLE-API]` obligations above with exact quantitative assertions.\n"
                    "- **PRIORITY 2**: Apply `[O4]` differential cross-consistency (e.g., exact algebraic identities, matrix/unitary "
                    "comparison against independent analytical formulas, gate/channel action on superposition states `|+> / |+i>`, "
                    "non-commuting qubit-swap asymmetry `[I5]`, and boundary/exception contracts), strictly obeying the contract-safe equivalence rules below."
                )
            p_body = (
                f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (White-Box Q-SemCov Hardening Round {r_idx}/2).\n"
                f"{sem_section}{uncov_note}"
                f"{SHARED_QUANTUM_TOOLBOX}\n{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
                f"{working_preamble}{alg_ctx}\n\n{focus}\n{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
                f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
            )
            _run_round(f"QSEMCOV_R{r_idx}", r_idx, p_body, max_att=2)
        else:
            if r_idx == 1:
                focus = (
                    "Round 1/2 Focus (Priority-1 Quantum Semantic Non-Degeneracy + Full-Module Quantum Hardening):\n"
                    "- Write comprehensive standalone pytest functions (`def test_qsc_noobs_r1_*`).\n"
                    "- **PRIORITY 1**: Proactively avoid degenerate quantum inputs and shallow assertions across the module! Specifically:\n"
                    "    * For algebraic adjoint/conjugate/inverse/transpose operations (`.conj()/.dag()/.inverse()/.T`): construct general complex, "
                    "non-Hermitian, non-symmetric, or non-self-inverse (e.g. S/T/non-Clifford/asymmetric 2-qubit) inputs so the operation "
                    "strictly changes the object, and assert exact quantitative outputs (NOT just shape/type/norm)!\n"
                    "    * For lookup/dispatch tables (e.g. Pauli/gate/label tables): invoke the public API across all distinct keys and assert their exact "
                    "matrix/phase/gate semantics (e.g., exact complex phase, exact unitary matrix or gate action)!\n"
                    "    * For complex/phase expressions: supply fractional/complex/higher-dimensional parameters producing nonzero imaginary phase, "
                    "and assert the exact real & imaginary components (or phase-sensitive observables)!\n"
                    "- **PRIORITY 2 (Full-Module Breadth)**: Also systematically harden the remaining public functions/classes across the "
                    "module using `[I1]–[I6]` paired with `[O1]–[O3]`, strictly obeying the contract-safe equivalence rules below."
                )
            else:
                focus = (
                    "Round 2/2 Focus (Close Remaining Semantic Gaps + Strong Quantitative/Differential & Boundary Hardening):\n"
                    "- Write comprehensive standalone pytest functions (`def test_qsc_noobs_r2_*`).\n"
                    "- **PRIORITY 1**: Close any remaining degenerate algebraic operations, unexercised table keys, zero-phase paths, "
                    "or shallow assertions with exact quantitative assertions.\n"
                    "- **PRIORITY 2**: Apply `[O4]` differential cross-consistency (e.g., exact algebraic identities, matrix/unitary "
                    "comparison against independent analytical formulas, gate/channel action on superposition states `|+> / |+i>`, "
                    "non-commuting qubit-swap asymmetry `[I5]`, and boundary/exception contracts), strictly obeying the contract-safe equivalence rules below."
                )
            p_body = (
                f"Module `{mi}` currently achieves {base_cov_pct:.1f}% valid line coverage (Quantum Semantic Hardening Round {r_idx}/2).\n"
                f"{uncov_note}"
                f"{SHARED_QUANTUM_TOOLBOX}\n{EQUIVALENCE_SAFE_ASSERTION_RULES}\n\n"
                f"{working_preamble}{alg_ctx}\n\n{focus}\n{HIGH_LEVEL_QUANTUM_PRINCIPLES}{BUDGET_NOTE}\n"
                f"Target module source (docstring-compacted):\n```python\n{compact_full_src}\n```"
            )
            _run_round(f"NOOBS_R{r_idx}", r_idx, p_body, max_att=2)

    final_sem = _measure_sem("FINAL") if enable_qsemcov else {}
    final_code = _strict_merge(accepted_snippets, target_file, target_py)
    pre_gate_code = _strict_merge(pre_gate_snippets, target_file, target_py) if pre_gate_snippets is not None else None
    p3_wall = round(time.perf_counter() - t0, 2)
    bm = base_state.get("base_meta") or {}
    st_llm = llm.stats()
    p3_in, p3_out = llm.prompt_tokens, llm.completion_tokens
    cand_tot = fp_agg["cand_total_fns"]

    meta = {
        "profile": profile_cfg["profile"],
        "family": profile_cfg["family"],
        "protocol": profile_cfg["protocol"],
        "endpoint_url": profile_cfg["endpoint_url"],
        "requested_model": profile_cfg["model"],
        "api_calls": int(bm.get("api_calls", 0)) + llm.calls_used,
        "p3_calls_used": llm.calls_used,
        "p3_max_calls": p3_budget,
        "enable_qsemcov": enable_qsemcov,
        "enable_equiv_gate": enable_equiv_gate,
        "input_tokens": int(bm.get("input_tokens", 0)) + p3_in,
        "output_tokens": int(bm.get("output_tokens", 0)) + p3_out,
        "reasoning_tokens": int(bm.get("reasoning_tokens", 0)) + llm.reasoning_tokens,
        "cached_tokens": int(bm.get("cached_tokens", 0)) + llm.cached_tokens,
        "cache_write_tokens": int(bm.get("cache_write_tokens", 0)) + llm.cache_write_tokens,
        "total_tokens": int(bm.get("total_tokens", 0)) + p3_in + p3_out,
        "base_tokens": int(bm.get("total_tokens", 0)),
        "p3_tokens": p3_in + p3_out,
        "p3_input_tokens": p3_in,
        "p3_output_tokens": p3_out,
        "p3_reasoning_tokens": llm.reasoning_tokens,
        "p3_cached_tokens": llm.cached_tokens,
        "p3_cache_write_tokens": llm.cache_write_tokens,
        "llm_error_count": int(bm.get("llm_error_count", 0)) + llm.error_count,
        "p3_llm_error_count": llm.error_count,
        "llm_errors": list(llm.errors),
        "length_truncations": int(bm.get("length_truncations", 0)) + llm.length_truncations,
        "p3_length_truncations": llm.length_truncations,
        "finish_reasons": list(llm.finish_reasons),
        "temperature_echoes": sorted(set(bm.get("temperature_echoes") or []) | set(st_llm["temperature_echoes"])),
        "reasoning_echo_sample": st_llm["reasoning_echo_sample"] or bm.get("reasoning_echo_sample"),
        "call_records": st_llm["call_records"],
        "gen_wall_sec": round(float(bm.get("gen_wall_sec", 0.0)) + p3_wall, 2),
        "base_wall_sec": float(bm.get("gen_wall_sec", 0.0)),
        "p3_wall_sec": p3_wall,
        "diag_probe_wall_sec": round(diag_wall_sec, 2),
        "returned_models": sorted(set(bm.get("returned_models") or []) | llm.returned_models),
        "toolbox_sha256": sha256_str(SHARED_QUANTUM_TOOLBOX),
        "qsemcov_sha256": sha256_file(BENCH_DIR / "qsemcov.py"),
        "candidate_fn_stats": {
            **fp_agg,
            "candidate_fp_rate_pct": round(100.0 * fp_agg["cand_failed_fns"] / cand_tot, 2) if cand_tot > 0 else 0.0,
        },
        "qsemcov_initial_pct": initial_sem.get("qsemcov_pct") if initial_sem else None,
        "qsemcov_final_pct": final_sem.get("qsemcov_pct") if final_sem else None,
        "qsemcov_logs": sem_logs,
        "round_logs": round_logs,
        "eqgate_audit": eqgate_audit,
        "eqgate_rejected_total": sum(x["rejected_count"] for x in eqgate_audit),
    }
    return final_code, meta, pre_gate_code


# ---------------------------------------------------------------------------
# 4. Design Verification, Freeze & Reporting
# ---------------------------------------------------------------------------

def verify_design_integrity(design_dir: Path, exp2_dir: Path) -> dict[str, str]:
    sha_file = design_dir / "source_sha256.txt"
    store.require(sha_file.exists(), f"Missing {sha_file}")
    verified: dict[str, str] = {}
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        exp_h, fname = line.split()
        cand = design_dir / fname
        if not cand.exists():
            cand = exp2_dir / fname
        store.require(cand.exists(), f"Missing design source file: {fname}")
        act_h = sha256_file(cand)
        store.require(act_h == exp_h, f"SHA-256 mismatch on {fname}: expected {exp_h}, got {act_h}")
        verified[fname] = act_h
    return verified


def load_design_tasks(design_dir: Path, profile: str) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    mods_rows = list(csv.DictReader((design_dir / "modules.csv").open(encoding="utf-8-sig")))
    tasks_rows = [
        r for r in csv.DictReader((design_dir / "tasks.csv").open(encoding="utf-8-sig"))
        if r["profile"] == profile
    ]
    store.require(len(tasks_rows) > 0, f"No tasks found in tasks.csv for profile '{profile}'")
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for r in tasks_rows:
        by_mod.setdefault(r["module"], []).append(r)
    for m, lst in by_mod.items():
        lst.sort(key=lambda x: int(x["order"]))
    return mods_rows, by_mod


def _write_or_verify_freeze(
    runs_dir: Path,
    exp2_dir: Path,
    design_dir: Path,
    profile_cfg: dict[str, Any],
    sel_mods: list[dict[str, Any]],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
) -> str:
    files_to_hash = {
        "run_exp2_cross_model.py": Path(__file__),
        "run_exp2_eval.py": BENCH_DIR / "run_exp2_eval.py",
        "qsemcov.py": BENCH_DIR / "qsemcov.py",
        "quprobe_v5.py": BENCH_DIR / "quprobe_v5.py",
        "equiv_fp_eval.py": BENCH_DIR / "equiv_fp_eval.py",
        "exp2_grading.py": BENCH_DIR / "exp2_grading.py",
        "exp2_run_store.py": BENCH_DIR / "exp2_run_store.py",
        "exp2_manifest.json": exp2_dir / "exp2_manifest.json",
        "exp2_frozen_mutants.json": exp2_dir / "exp2_frozen_mutants.json",
        "design/modules.csv": design_dir / "modules.csv",
        "design/tasks.csv": design_dir / "tasks.csv",
    }
    fhashes = {k: sha256_file(p) for k, p in files_to_hash.items()}
    mod_inputs: dict[str, str] = {}
    for m in sel_mods:
        mi = m["module_import"]
        fhashes["target/" + mi] = sha256_file(Path(m["module_path"]))
        mod_inputs[mi] = store.digest([m, mutants_by_mod[mi]])

    metadata = {
        "schema": store.SCHEMA,
        "experiment": "exp2_cross_model_v1",
        "profile": profile_cfg["profile"],
        "family": profile_cfg["family"],
        "requested_model": profile_cfg["model"],
        "protocol": profile_cfg["protocol"],
        "endpoint_sha256": sha256_str(profile_cfg["endpoint_url"]),
        "reasoning_effort": profile_cfg.get("reasoning_effort"),
        "planned_arms": ALL_ARMS,
        "planned_modules": sorted(m["module_import"] for m in sel_mods),
        "files": fhashes,
        "module_inputs": mod_inputs,
    }
    freeze_id = store.digest(metadata)
    freeze_path = runs_dir / store.FREEZE
    if freeze_path.exists():
        old = store.read_json(freeze_path)
        store.require(
            old.get("freeze_id") == freeze_id,
            f"Freeze mismatch in {freeze_path}; protocol/code/config changed since previous runs.",
        )
        return freeze_id
    payload = {**metadata, "freeze_id": freeze_id, "created_at": datetime.now().isoformat(timespec="seconds")}
    store.atomic_json(freeze_path, payload)
    return freeze_id


def _exact_wilcoxon_p(diffs: list[float]) -> float | None:
    nz = [d for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
    except Exception:
        return None


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> list[float]:
    if not diffs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 2), round(means[int(0.975 * n_boot)], 2)]


def build_profile_report(
    cm_dir: Path,
    profile: str,
    runs_dir: Path,
    sel_mods: list[dict[str, Any]],
    mutants_by_mod: dict[str, list[dict[str, Any]]],
    profile_cfg: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    mods = [m["module_import"] for m in sel_mods]
    fw_by_mod = {m["module_import"]: m["framework"] for m in sel_mods}

    arms_data: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ALL_ARMS:
        d = runs_dir / arm
        recs: dict[str, dict[str, Any]] = {}
        for mi in mods:
            p = d / f"{mi}.json"
            if p.exists():
                recs[mi] = store.read_json(p)
        arms_data[arm] = recs

    missing = [f"{arm}/{mi}" for arm in ALL_ARMS for mi in mods if mi not in arms_data[arm]]
    is_complete = (len(missing) == 0)

    def _summarize(arm: str, subset_mods: list[str]) -> dict[str, Any]:
        recs = arms_data[arm]
        ms = [mi for mi in subset_mods if mi in recs]
        if not ms:
            return {"arm": arm, "n": 0}
        lcs, bcs, mut_pcts, qmut_pcts = [], [], [], []
        full_toks, p3_toks, reas_toks, cached_toks, calls, wall_s, diag_s = [], [], [], [], [], [], []
        mk = mt = qk = qt = cov_q = efp = echk = p3fp = p3chk = vpass = empty = err_cnt = trunc_cnt = 0
        p3_mod_fp = p3_mod_chk = p3_tr_fp = p3_tr_chk = eq_rej = 0
        qsc_init, qsc_fin = [], []
        ret_models: set[str] = set()
        temp_echoes: set[str] = set()
        p3_trig_mods = 0
        for mi in ms:
            r = recs[mi]
            sb = r.get("passing_only_sandbox") or r["sandbox"]
            mu = r.get("passing_only_mutation") or r["mutation"]
            eq = r.get("equiv_fp") or {}
            p3 = r.get("p3_equiv_fp") or {}
            gm = r.get("gen_meta") or {}
            for rm in (gm.get("returned_models") or []):
                ret_models.add(str(rm))
            for te in (gm.get("temperature_echoes") or []):
                temp_echoes.add(str(te))
            v = (r.get("sandbox") or {}).get("verdict", "")
            if v == "VALID_PASS":
                vpass += 1
            if v in ("EMPTY_OUTPUT", "INFRA_ERROR", "TIMEOUT") or sb.get("valid_line_coverage_pct", 0.0) == 0.0:
                empty += 1
            lcs.append(float(sb.get("valid_line_coverage_pct", 0.0)))
            bcs.append(float(sb.get("valid_branch_coverage_pct", 0.0)))
            mut_pcts.append(float(mu.get("fixed_mutation_score_pct", 0.0)))
            qmut_pcts.append(float(mu.get("fixed_quantum_mutation_score_pct", 0.0)))
            mk += int(mu["killed_total"]); mt += int(mu["total_fixed_mutants"])
            qk += int(mu["quantum_killed"]); qt += int(mu["quantum_fixed_mutants"])
            dets = r.get("passing_only_mutation_details") or r.get("mutation_details") or []
            cov_q += sum(1 for d in dets if str(d.get("family", "")).upper() == "QUANTUM" and d.get("is_line_covered"))
            if not eq.get("incomplete"):
                efp += int(eq.get("total_false_positives", 0))
                echk += int(eq.get("total_triggered_checks", 0))
            if arm != "BASE":
                c_p3 = int(p3.get("p3_total_triggered", 0))
                if c_p3 > 0:
                    p3_trig_mods += 1
                p3fp += int(p3.get("p3_total_fp", 0))
                p3chk += c_p3
                for tname, td in (p3.get("per_transform") or {}).items():
                    if tname == "EQ_CIRCUIT_TRANSPILE_REWRITE":
                        p3_tr_fp += int(td.get("p3_fp", 0))
                        p3_tr_chk += int(td.get("p3_triggered", 0))
                    else:
                        p3_mod_fp += int(td.get("p3_fp", 0))
                        p3_mod_chk += int(td.get("p3_triggered", 0))
            full_toks.append(float(gm.get("total_tokens", 0)))
            p3_toks.append(float(gm.get("p3_tokens", 0)))
            reas_toks.append(float(gm.get("reasoning_tokens", 0)))
            cached_toks.append(float(gm.get("cached_tokens", 0)))
            calls.append(float(gm.get("api_calls", 0)))
            wall_s.append(float(gm.get("gen_wall_sec", 0.0)))
            diag_s.append(float(gm.get("diag_probe_wall_sec", 0.0)))
            if int(gm.get("llm_error_count", 0) or 0) > 0:
                err_cnt += 1
            trunc_cnt += int(gm.get("length_truncations", 0) or 0)
            eq_rej += int(gm.get("eqgate_rejected_total", 0) or 0)
            if gm.get("qsemcov_initial_pct") is not None:
                qsc_init.append(float(gm["qsemcov_initial_pct"]))
            if gm.get("qsemcov_final_pct") is not None:
                qsc_fin.append(float(gm["qsemcov_final_pct"]))

        ck, ct = mk - qk, mt - qt
        return {
            "arm": arm,
            "n": len(ms),
            "returned_models": sorted(ret_models),
            "temperature_echoes": sorted(temp_echoes),
            "valid_pass_3x": vpass,
            "empty_or_zero": empty,
            "llm_error_runs": err_cnt,
            "length_truncations": trunc_cnt,
            "lc_pct": round(statistics.mean(lcs), 2),
            "bc_pct": round(statistics.mean(bcs), 2),
            "mut_killed": mk,
            "mut_total": mt,
            "mut_micro_pct": round(100.0 * mk / mt, 2) if mt else 0.0,
            "qtm_killed": qk,
            "qtm_total": qt,
            "qtm_micro_pct": round(100.0 * qk / qt, 2) if qt else 0.0,
            "qtm_macro_pct": round(statistics.mean(qmut_pcts), 2),
            "cls_minus_qtm_pp": round(100.0 * ck / ct - 100.0 * qk / qt, 2) if (ct and qt) else 0.0,
            "cond_qtm_pct": round(100.0 * qk / cov_q, 2) if cov_q else 0.0,
            "all_eqfp": f"{efp}/{echk}",
            "all_eqfp_pct": round(100.0 * efp / echk, 2) if echk else None,
            "p3_eqfp": "N/A" if (arm == "BASE" or p3chk == 0) else f"{p3fp}/{p3chk}",
            "p3_eqfp_pct": round(100.0 * p3fp / p3chk, 2) if (arm != "BASE" and p3chk > 0) else None,
            "p3_triggered_modules": p3_trig_mods,
            "p3_modeled_eqfp": "N/A" if (arm == "BASE" or p3_mod_chk == 0) else f"{p3_mod_fp}/{p3_mod_chk}",
            "p3_unseen_transpile_eqfp": "N/A" if (arm == "BASE" or p3_tr_chk == 0) else f"{p3_tr_fp}/{p3_tr_chk}",
            "eqgate_rejected_total": eq_rej,
            "avg_calls": round(statistics.mean(calls), 2),
            "avg_full_method_tokens_k": round(statistics.mean(full_toks) / 1000.0, 1),
            "avg_p3_tokens_k": round(statistics.mean(p3_toks) / 1000.0, 1),
            "sum_full_method_tokens": int(sum(full_toks)),
            "sum_p3_tokens": int(sum(p3_toks)),
            "sum_reasoning_tokens": int(sum(reas_toks)),
            "sum_cached_tokens": int(sum(cached_toks)),
            "avg_wall_sec": round(statistics.mean(wall_s), 1),
            "avg_diag_sec": round(statistics.mean(diag_s), 1),
            "qsemcov_initial_macro": round(statistics.mean(qsc_init), 2) if qsc_init else None,
            "qsemcov_final_macro": round(statistics.mean(qsc_fin), 2) if qsc_fin else None,
        }

    def _paired(arm_a: str, arm_b: str, subset_mods: list[str]) -> dict[str, Any]:
        ra, rb = arms_data[arm_a], arms_data[arm_b]
        shared = [mi for mi in subset_mods if mi in ra and mi in rb]
        if not shared:
            return {"pair": f"{arm_a} vs {arm_b}", "n": 0}
        dq, dm = [], []
        w = t = l = oa_t = ob_t = oa_q = ob_q = 0
        for mi in shared:
            ma = ra[mi].get("passing_only_mutation") or ra[mi]["mutation"]
            mb = rb[mi].get("passing_only_mutation") or rb[mi]["mutation"]
            d1 = float(ma["fixed_quantum_mutation_score_pct"]) - float(mb["fixed_quantum_mutation_score_pct"])
            d2 = float(ma["fixed_mutation_score_pct"]) - float(mb["fixed_mutation_score_pct"])
            dq.append(d1); dm.append(d2)
            if d1 > 1e-9: w += 1
            elif d1 < -1e-9: l += 1
            else: t += 1
            da = {x["mutant_id"]: bool(x.get("killed")) for x in (ra[mi].get("passing_only_mutation_details") or [])}
            db = {x["mutant_id"]: bool(x.get("killed")) for x in (rb[mi].get("passing_only_mutation_details") or [])}
            for fm in mutants_by_mod[mi]:
                mid = fm["mutant_id"]
                k1, k2 = da.get(mid, False), db.get(mid, False)
                if k1 and not k2:
                    oa_t += 1
                    if fm["family"] == "QUANTUM": oa_q += 1
                elif k2 and not k1:
                    ob_t += 1
                    if fm["family"] == "QUANTUM": ob_q += 1
        return {
            "pair": f"{arm_a} vs {arm_b}",
            "n": len(shared),
            "delta_qmut_macro_pp": round(statistics.mean(dq), 2),
            "ci95_qmut_pp": _bootstrap_ci(dq),
            "wilcoxon_p_qmut": _exact_wilcoxon_p(dq),
            "delta_mut_macro_pp": round(statistics.mean(dm), 2),
            "wtl_qmut": f"{w}W/{t}T/{l}L",
            "mcnemar_total": {"only_a": oa_t, "only_b": ob_t, "p": _exact_mcnemar_p(oa_t, ob_t)},
            "mcnemar_qtm": {"only_a": oa_q, "only_b": ob_q, "p": _exact_mcnemar_p(oa_q, ob_q)},
        }

    arms_all = {a: _summarize(a, mods) for a in ALL_ARMS}
    mods_no_qsd = [m for m in mods if m != "qiskit.synthesis.unitary.qsd"]
    arms_no_qsd = {a: _summarize(a, mods_no_qsd) for a in ALL_ARMS}

    # Actual billed total: BASE once + P3 of each of the 3 branches
    billed_base = arms_all["BASE"].get("sum_full_method_tokens", 0)
    billed_p3 = sum(arms_all[a].get("sum_p3_tokens", 0) for a in P3_ARMS)
    billed_total = billed_base + billed_p3

    paired = {
        "Full_vs_NoObs": _paired("QSemCov_Full", "QSemCov_NoObs_SameBudget", mods),
        "Full_vs_BASE": _paired("QSemCov_Full", "BASE", mods),
        "Full_vs_NoGate": _paired("QSemCov_Full", "QSemCov_no_EqGate", mods),
        "Full_vs_NoObs_no_qsd": _paired("QSemCov_Full", "QSemCov_NoObs_SameBudget", mods_no_qsd),
    }

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": profile,
        "family": profile_cfg["family"],
        "requested_model": profile_cfg["model"],
        "endpoint_url": profile_cfg["endpoint_url"],
        "protocol": profile_cfg["protocol"],
        "complete": is_complete,
        "missing": missing,
        "actual_billed_tokens": {"base_once": billed_base, "p3_all_3_branches": billed_p3, "total": billed_total},
        "arms": arms_all,
        "arms_excluding_qsd": arms_no_qsd,
        "paired": paired,
    }

    prof_out = cm_dir / "reports"
    prof_out.mkdir(parents=True, exist_ok=True)
    store.atomic_json(prof_out / f"SUMMARY_{profile}.json", summary)

    lines = [
        f"# Cross-Model Experiment Report — Profile `{profile}` (`{profile_cfg['model']}`)",
        "",
        f"- **Generated**: `{summary['generated_at']}` | **Complete**: `{is_complete}` (`{len(missing)}` missing)",
        f"- **Channel**: `{profile_cfg['endpoint_url']}` (`{profile_cfg['protocol']}`) | **Requested**: `{profile_cfg['model']}` | **Returned**: `{arms_all['BASE'].get('returned_models', [])}`",
        f"- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `{billed_total:,}` (`BASE={billed_base:,}`, `3×P3={billed_p3:,}`)",
        "",
        "## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)",
        "",
        "| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ALL_ARMS:
        s = arms_all[arm]
        if s["n"] == 0:
            lines.append(f"| `{arm}` | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        qsc = f"{s['qsemcov_final_macro']:.1f}%" if s["qsemcov_final_macro"] is not None else "—"
        all_fp = f"{s['all_eqfp']} ({s['all_eqfp_pct']}%)" if s["all_eqfp_pct"] is not None else s["all_eqfp"]
        p3_fp = (
            f"{s['p3_eqfp']} ({s['p3_modeled_eqfp']} / {s['p3_unseen_transpile_eqfp']} · {s['p3_triggered_modules']}m)"
            if s["p3_eqfp"] != "N/A" else "N/A"
        )
        lines.append(
            f"| `{arm}` | {s['n']} ({s['valid_pass_3x']}) | {s['lc_pct']:.1f}% / {s['bc_pct']:.1f}% | "
            f"**{s['mut_micro_pct']:.1f}%** ({s['mut_killed']}/{s['mut_total']}) | "
            f"**{s['qtm_micro_pct']:.1f}%** / {s['qtm_macro_pct']:.1f}% ({s['qtm_killed']}/{s['qtm_total']}) | "
            f"{qsc} | {all_fp} | {p3_fp} | {s['eqgate_rejected_total']} | "
            f"{s['avg_full_method_tokens_k']:.1f}k ({s['avg_p3_tokens_k']:.1f}k) | "
            f"{s['sum_reasoning_tokens']//1000}k / {s['sum_cached_tokens']//1000}k |"
        )

    lines += [
        "",
        "## Table 2: Paired Comparisons",
        "",
        "| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, p in paired.items():
        if p["n"] == 0:
            continue
        wp = f"{p['wilcoxon_p_qmut']:.4g}" if p["wilcoxon_p_qmut"] is not None else "N/A"
        mt_ = p["mcnemar_total"]; mq_ = p["mcnemar_qtm"]
        lines.append(
            f"| `{key}` | {p['n']} | `{p['delta_qmut_macro_pp']:+.2f}pp` `{p['ci95_qmut_pp']}` | "
            f"`{wp}` | `{p['wtl_qmut']}` | `{mt_['only_a']}:{mt_['only_b']}` (`p={mt_['p']:.4g}`) | "
            f"`{mq_['only_a']}:{mq_['only_b']}` (`p={mq_['p']:.4g}`) |"
        )

    lines += [
        "",
        "## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)",
        "",
        "| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mi in mods:
        qt_m = sum(1 for fm in mutants_by_mod[mi] if fm["family"] == "QUANTUM")
        cells = []
        for arm in ALL_ARMS:
            r = arms_data[arm].get(mi)
            if not r:
                cells.append("—")
            else:
                mu = r.get("passing_only_mutation") or r["mutation"]
                cells.append(f"{mu['killed_total']}/20 · {mu['quantum_killed']}/{mu['quantum_fixed_mutants']}")
        rf = arms_data["QSemCov_Full"].get(mi)
        p3f = (rf.get("p3_equiv_fp") or {}) if rf else {}
        p3s = f"{p3f.get('p3_total_fp', 0)}/{p3f.get('p3_total_triggered', 0)}" if p3f.get("p3_total_triggered", 0) else "N/A"
        lines.append(f"| `{mi}` | `{fw_by_mod[mi]}` | {qt_m} | {cells[0]} | {cells[1]} | {cells[2]} | **{cells[3]}** | {p3s} |")

    store.atomic_text(prof_out / f"REPORT_{profile}.md", "\n".join(lines) + "\n")

    if is_complete:
        final_hashes: dict[str, str] = {}
        for arm in ALL_ARMS:
            for mi in mods:
                for suf in (".generated.json", ".json", ".py", ".state.json", ".pre_gate.py"):
                    p = store.path_for(runs_dir, arm, mi, suf)
                    if p.exists():
                        final_hashes[f"runs/{profile}/{arm}/{mi}{suf}"] = sha256_file(p)
        fp = runs_dir / store.FREEZE
        if fp.exists():
            final_hashes[f"runs/{profile}/{store.FREEZE}"] = sha256_file(fp)
        for rep in (f"SUMMARY_{profile}.json", f"REPORT_{profile}.md"):
            rp = prof_out / rep
            if rp.exists():
                final_hashes[f"reports/{rep}"] = sha256_file(rp)
        store.atomic_json(
            runs_dir / store.FINAL,
            {
                "sealed_at": datetime.now().isoformat(timespec="seconds"),
                "profile": profile,
                "requested_model": profile_cfg["model"],
                "returned_models": arms_all["BASE"].get("returned_models", []),
                "files": final_hashes,
            },
        )
    return is_complete, summary


# ---------------------------------------------------------------------------
# 5. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="QuProbe Cross-Model Supplemental Experiment Runner.")
    ap.add_argument("--profile", required=True, help="Profile name from models.local.toml (e.g., gpt_luna)")
    ap.add_argument("--cm-dir", type=Path, default=DEFAULT_CM_DIR)
    ap.add_argument("--exp2-dir", type=Path, default=DEFAULT_EXP2_DIR)
    ap.add_argument("--config", type=Path, default=None, help="Path to models.local.toml")
    ap.add_argument("--modules", nargs="*", default=None, help="Optional subset of modules to run")
    ap.add_argument("--preflight-kraus", action="store_true", help="Run ONLY Kraus (1x4=4 runs) per README Step 3")
    ap.add_argument("--workers", type=int, default=2, help="Parallel module groups (each runs order 1..4 inside)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cm_dir = args.cm_dir.resolve()
    exp2_dir = args.exp2_dir.resolve()
    design_dir = cm_dir / "design"
    config_path = (args.config or (cm_dir / "models.local.toml")).resolve()
    runs_dir = cm_dir / "runs" / args.profile

    verify_design_integrity(design_dir, exp2_dir)
    profile_cfg = load_profile_config(config_path, args.profile)
    mods_rows, tasks_by_mod = load_design_tasks(design_dir, args.profile)

    manifest = store.read_json(exp2_dir / "exp2_manifest.json")
    mutants_raw = store.read_json(exp2_dir / "exp2_frozen_mutants.json")
    mutants_by_mod = mutants_raw.get("mutants_by_module") or mutants_raw
    mod_info_map = {m["module_import"]: m for m in manifest["quantum_modules"]}

    all_12_mods = [mod_info_map[r["module"]] for r in mods_rows]
    # Verify exact mutant IDs match modules.csv
    for r in mods_rows:
        mi = r["module"]
        expected_ids = r["mutant_ids"].split(";")
        actual_ids = [x["mutant_id"] for x in mutants_by_mod[mi]]
        store.require(actual_ids == expected_ids, f"Mutant ID mismatch on {mi}")

    if args.report_only:
        ok, _ = build_profile_report(cm_dir, args.profile, runs_dir, all_12_mods, mutants_by_mod, profile_cfg)
        print(f"[REPORT] profile={args.profile} complete={ok} -> {cm_dir / 'reports' / f'REPORT_{args.profile}.md'}", flush=True)
        return 0 if ok else 1

    if args.preflight_kraus:
        run_mods = [m for m in all_12_mods if m["module_import"] == KRAUS_MODULE]
    elif args.modules:
        sel = set(args.modules)
        run_mods = [m for m in all_12_mods if m["module_import"] in sel]
    else:
        # Keep Kraus first (already completed if preflight ran), then remaining modules LPT-ordered
        kraus = [m for m in all_12_mods if m["module_import"] == KRAUS_MODULE]
        rest = sorted(
            [m for m in all_12_mods if m["module_import"] != KRAUS_MODULE],
            key=lambda m: int(m.get("exec_lines", 0)) + 2 * int(m.get("branch_headers", 0)),
            reverse=True,
        )
        run_mods = kraus + rest

    if args.dry_run:
        print(
            f"[DRY-RUN] profile={args.profile} model={profile_cfg['model']} protocol={profile_cfg['protocol']} "
            f"endpoint={profile_cfg['endpoint_url']} mods={len(run_mods)}/12",
            flush=True,
        )
        for m in run_mods:
            mi = m["module_import"]
            store.require(Path(m["module_path"]).exists(), f"Missing {mi}")
            store.require(Path(m["target_python"]).exists(), f"Missing python for {mi}")
            seq = [f"{t['order']}:{t['arm']}({t['new_call_cap']})" for t in tasks_by_mod[mi]]
            print(f"  {mi:55s} | {' -> '.join(seq)}")
        print("[DRY-RUN] 0-API integrity & SHA-256 verification PASSED.", flush=True)
        return 0

    with store.exclusive_directory(runs_dir):
        freeze_id = _write_or_verify_freeze(runs_dir, exp2_dir, design_dir, profile_cfg, all_12_mods, mutants_by_mod)
        print(
            f"[START] profile={args.profile} model={profile_cfg['model']} protocol={profile_cfg['protocol']} "
            f"freeze={freeze_id[:12]} mods={len(run_mods)} workers={args.workers}",
            flush=True,
        )

        failures: list[str] = []

        def _run_module_group(m: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]]]:
            mi = m["module_import"]
            muts = mutants_by_mod[mi]
            seq = tasks_by_mod[mi]
            results_mod: dict[str, dict[str, Any]] = {}

            # Order 1: BASE
            base_task = seq[0]
            store.require(base_task["arm"] == "BASE", f"Expected order 1 BASE for {mi}, got {base_task['arm']}")
            base_cap = int(base_task["new_call_cap"])
            gen_path = store.path_for(runs_dir, "BASE", mi, ".generated.json")
            if gen_path.exists():
                base_entry = store.load_checkpoint(runs_dir, "BASE", mi, freeze_id)
            else:
                last_code, last_meta, last_state = "", {}, {}
                for attempt in range(3):
                    code, meta, state = _generate_base_cm(m, profile_cfg, base_budget=base_cap)
                    meta["token_usage_complete"] = _known_token_usage(meta, {})
                    meta["infra_retry_count"] = attempt
                    meta["shared_base"] = base_task["shared_base"]
                    state["base_meta"] = meta
                    last_code, last_meta, last_state = code, meta, state
                    if not _generation_outage(code, meta, {}) and int(meta.get("llm_error_count", 0) or 0) == 0:
                        break
                    print(f"  [RETRY BASE] {args.profile}/{mi}: att={attempt+1} errs={meta.get('llm_error_count')}", flush=True)
                    time.sleep(5)
                store.require(
                    not _generation_outage(last_code, last_meta, {}) and int(last_meta.get("llm_error_count", 0) or 0) == 0,
                    f"BASE/{mi}: LLM outage persisted across 3 attempts",
                )
                base_entry = store.checkpoint(runs_dir, "BASE", mi, {"BASE": last_code}, last_meta, freeze_id, state=last_state)

            base_rec = _grade_checkpoint(runs_dir, base_entry, "BASE", m, muts)
            sb_base = base_rec.get("passing_only_sandbox") or base_rec["sandbox"]
            base_state = {
                **base_entry["base_state"],
                "base_cov_pct": sb_base["valid_line_coverage_pct"],
                "generation_sha256": base_entry["sha256"],
            }
            sp = store.path_for(runs_dir, "BASE", mi, ".state.json")
            if not sp.exists():
                store.atomic_json(sp, base_state)
            results_mod["BASE"] = base_rec

            mu_b = base_rec.get("passing_only_mutation") or base_rec["mutation"]
            eq_b = base_rec.get("equiv_fp") or {}
            gm_b = base_rec.get("gen_meta") or {}
            print(
                f"  [DONE 1/4] {args.profile:9s} | {'BASE':24s} | {mi:45s} | "
                f"LC={sb_base['valid_line_coverage_pct']:5.1f}% Mut={mu_b['killed_total']:2d}/20 "
                f"QTM={mu_b['quantum_killed']:2d}/{mu_b['quantum_fixed_mutants']:2d} | "
                f"EqFP={eq_b.get('total_false_positives',0)}/{eq_b.get('total_triggered_checks',0)} | "
                f"Tok={gm_b.get('total_tokens',0)/1000:5.1f}k ret={gm_b.get('returned_models')}",
                flush=True,
            )

            base_id = base_state["generation_sha256"]
            base_names = set(base_state["base_test_names"])
            base_meta = base_state.get("base_meta") or {}
            base_errs = int(base_meta.get("llm_error_count", 0) or 0)

            # Orders 2, 3, 4: Independent P3 branches in rotated order from tasks.csv
            for task in seq[1:]:
                arm = task["arm"]
                p3_cap = int(task["new_call_cap"])
                ord_i = int(task["order"])
                gp = store.path_for(runs_dir, arm, mi, ".generated.json")
                if gp.exists():
                    entry = store.load_checkpoint(runs_dir, arm, mi, freeze_id, base_id)
                else:
                    last_code, last_meta, last_pre = "", {}, None
                    for attempt in range(3):
                        code, meta, pre_code = _run_p3_branch_cm(arm, m, base_state, profile_cfg, p3_budget=p3_cap)
                        p3_errs = max(0, int(meta.get("llm_error_count", 0) or 0) - base_errs)
                        meta["token_usage_complete"] = _known_token_usage(meta, base_meta)
                        meta["infra_retry_count"] = attempt
                        meta["shared_base"] = task["shared_base"]
                        meta["task_order"] = ord_i
                        last_code, last_meta, last_pre = code, meta, pre_code
                        if p3_errs == 0 and code.strip():
                            break
                        print(f"  [RETRY P3] {args.profile}/{arm}/{mi}: att={attempt+1} p3_errs={p3_errs}", flush=True)
                        time.sleep(5)
                    p3_errs_final = max(0, int(last_meta.get("llm_error_count", 0) or 0) - base_errs)
                    store.require(p3_errs_final == 0, f"{arm}/{mi}: LLM errors persisted across retry (p3_errs={p3_errs_final})")
                    if arm == "QSemCov_Full" and last_pre is not None:
                        pre_path = store.path_for(runs_dir, arm, mi, ".pre_gate.py")
                        store.atomic_text(pre_path, last_pre)
                        last_meta["pre_gate_py_sha256"] = sha256_str(last_pre)
                    entry = store.checkpoint(runs_dir, arm, mi, {arm: last_code}, last_meta, freeze_id, base_id=base_id)

                rec = _grade_checkpoint(runs_dir, entry, arm, m, muts, base_names=base_names)
                results_mod[arm] = rec
                sb = rec.get("passing_only_sandbox") or rec["sandbox"]
                mu = rec.get("passing_only_mutation") or rec["mutation"]
                eq = rec.get("equiv_fp") or {}
                p3 = rec.get("p3_equiv_fp") or {}
                gm = rec.get("gen_meta") or {}
                print(
                    f"  [DONE {ord_i}/4] {args.profile:9s} | {arm:24s} | {mi:45s} | "
                    f"LC={sb['valid_line_coverage_pct']:5.1f}% Mut={mu['killed_total']:2d}/20 "
                    f"QTM={mu['quantum_killed']:2d}/{mu['quantum_fixed_mutants']:2d} | "
                    f"AllFP={eq.get('total_false_positives',0)}/{eq.get('total_triggered_checks',0)} "
                    f"P3FP={p3.get('p3_total_fp',0)}/{p3.get('p3_total_triggered',0)} | "
                    f"P3Tok={gm.get('p3_tokens',0)/1000:5.1f}k Rej={gm.get('eqgate_rejected_total',0)}",
                    flush=True,
                )

            return mi, results_mod

        done_mods = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_run_module_group, m): m["module_import"] for m in run_mods}
            for fut in as_completed(futs):
                mi = futs[fut]
                try:
                    _, _ = fut.result()
                    done_mods += 1
                    build_profile_report(cm_dir, args.profile, runs_dir, all_12_mods, mutants_by_mod, profile_cfg)
                    print(f"  [MODULE COMPLETE {done_mods}/{len(run_mods)}] {args.profile} | {mi}", flush=True)
                except Exception as exc:
                    failures.append(f"{mi}: {exc}")
                    print(f"  [ERROR] {args.profile} | {mi}: {exc}\n{traceback.format_exc()[-600:]}", flush=True)

        ok, _ = build_profile_report(cm_dir, args.profile, runs_dir, all_12_mods, mutants_by_mod, profile_cfg)
        print(
            f"[FINISHED] profile={args.profile} ran_mods={len(run_mods)} failures={len(failures)} "
            f"full_12mod_complete={ok} report={cm_dir / 'reports' / f'REPORT_{args.profile}.md'}",
            flush=True,
        )
        return 0 if (not failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
