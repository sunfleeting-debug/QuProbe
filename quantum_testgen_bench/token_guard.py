"""Per-job conservative admission guard for local text-only Chat Completions."""
import json
from fair_archive import current, ledger
from contextvars import ContextVar
from contextlib import contextmanager

active = ContextVar("quprobe_token_guard", default=None)


class AccountingError(RuntimeError):
    pass


class Guard:
    def __init__(self, limit, initial=0, *, estimator="utf8_body_margin_v2"):
        if type(limit) is not int or type(initial) is not int or not 0 <= initial <= limit or limit <= 0:
            raise ValueError("invalid token budget")
        self.limit, self.initial, self.used = limit, initial, initial
        self.observed_total = initial
        self.violations = []
        self.events = []
        self.stopped = False
        self.pending = None
        if estimator not in {"utf8_body_margin_v2", "dsv4_chat_margin_v1", "dsv4_chat_margin_v2", "dsv4_chat_margin_v3"}:
            raise ValueError("unknown token estimator")
        self.estimator = estimator
        self.archive = current.get()
        self.method = None

    def admit(self, body):
        if self.pending is not None:
            raise AccountingError("previous request has no usage")
        if self.stopped:
            return False
        # Byte proxy with template margin, NOT the provider's chat tokenizer.
        for message in body["messages"]:
            content = message.get("content")
            if isinstance(content, str) or (content is None and message.get("tool_calls")):
                continue
            if isinstance(content, list) and all(x.get("type") == "text" for x in content):
                continue
            raise AccountingError("text and tool messages only")
        byte_bound = len(json.dumps(body, ensure_ascii=False).encode()) + 256 + 32*len(body["messages"])
        reserve = byte_bound
        self.details = {}
        if self.estimator in {"dsv4_chat_margin_v1", "dsv4_chat_margin_v2", "dsv4_chat_margin_v3"}:
            from deepseek_meter import estimate, history_tokens
            if body.get("model") != "DeepSeek":
                raise AccountingError("V4 estimator is scoped to the DeepSeek development route")
            estimate_tokens = estimate(body)
            if self.estimator in {"dsv4_chat_margin_v2", "dsv4_chat_margin_v3"}:
                history = history_tokens(body, include_alias=self.estimator == "dsv4_chat_margin_v3")
                self.details["history_tokens"] = history
                estimate_tokens += history
            # Leave room for differences in server-side templates and added system text.
            reserve = (estimate_tokens * 110 + 99) // 100 + 256 + 16*len(body["messages"])
            from collections import Counter
            self.details.update(estimated_prompt=estimate_tokens, byte_reserve=byte_bound,
                                roles=dict(Counter(m.get("role", "missing") for m in body["messages"])),
                                tools=len(body.get("tools") or []),
                                assistant_fields=sorted(set().union(
                                    *(m.keys() for m in body["messages"] if m.get("role") == "assistant"))))
        cap = min(body["max_tokens"], self.limit - self.used - reserve)
        if cap <= 0:
            self.stopped = True
            self.events.append(dict(status="blocked", reserve=reserve, **self.details))
            return False
        body["max_tokens"] = cap
        self.pending = (reserve, cap)
        self.observed_total = None  # Unknown until the provider reports a consistent total.
        ledger(self.archive,self,self.method)
        return True

    def settle(self, usage):
        if self.pending is None or self.violations:
            raise AccountingError("no outstanding request eligible for settlement")
        usage = usage if isinstance(usage, dict) else {}
        values = [usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")]
        if any(type(x) is not int or x < 0 for x in values) or not values[0]:
            self.violations.append("missing_or_invalid_usage")
            raise AccountingError("missing or invalid usage")
        prompt, completion, total = values
        reserve, cap = self.pending
        if prompt + completion != total:
            self.violations.append("inconsistent_usage")
        else:
            delta = prompt - self.details.get("estimated_prompt", prompt)
            self.details["prompt_delta"] = delta
            if prompt > reserve:
                self.violations.append("prompt_reserve_exceeded")
            self.observed_total = self.used + total
            if self.observed_total > self.limit:
                self.violations.append("budget_exceeded")
            if completion > cap:
                self.violations.append("completion_cap_exceeded")
        if self.violations:
            raise AccountingError(", ".join(self.violations))
        self.used += total
        self.events.append(dict(status="charged", reserve=reserve, cap=cap, prompt=prompt,
                                completion=completion, **self.details))
        self.pending = None
        ledger(self.archive,self,self.method)

    def note_finish(self, response):
        # Keep a bounded category only, never response text or tool arguments.
        event = self.events[-1]
        event["at_output_cap"] = event["completion"] == event["cap"]
        event.setdefault("finish_reason", "unknown")
        choices = response.get("choices") if isinstance(response, dict) else None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            reason = choices[0].get("finish_reason")
            if reason in ("stop", "length", "tool_calls", "function_call", "content_filter"):
                event["finish_reason"] = reason

    def audit(self, reported):
        if self.pending is not None or self.used != reported:
            raise AccountingError("unsettled request or mismatched run total")
        return dict(limit=self.limit, initial=self.initial, used=self.used, events=self.events,
                    stopped=self.stopped, estimator=self.estimator, observed_total=self.observed_total)


@contextmanager
def budget_job(mod, method, initial=0, *, relayed=False):
    if "dev_token_limit" not in mod:
        yield None
        return
    if relayed and method in {"B5_swe_agent", "B6_deepseek_harness"}:
        pass
    elif method not in {"BASE", "QSemCov_Full", "QSemCov_no_EqGate", "BASE_Extra4"}:
        raise AccountingError("unverified client path: " + method)
    guard = Guard(mod["dev_token_limit"], initial, estimator=mod.get("dev_estimator", "utf8_body_margin_v2"))
    guard.method = method
    ledger(guard.archive,guard,method)
    token = active.set(guard)
    try:
        yield guard
        if guard.pending is not None:
            raise AccountingError("missing provider usage")
    finally:
        active.reset(token)
