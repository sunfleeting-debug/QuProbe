import io
import json
from unittest.mock import patch
import pytest
from run_phase3_baselines import BudgetedLLMClient
from token_guard import AccountingError, active, budget_job

MSG = [{"role": "user", "content": "hello"}]

def client():
    return BudgetedLLMClient("https://example.invalid", "dummy", "dummy", 3)

def reply(usage):
    return io.BytesIO(json.dumps({"usage":usage,"choices":[{"message":{"content":"ok"}}]}).encode())

def test_shared_cost_clipping_and_stop():
    with budget_job({"dev_token_limit":1150}, "QSemCov_Full", 650) as g:
        c = client()
        with patch("urllib.request.urlopen", return_value=reply(dict(prompt_tokens=20,completion_tokens=4,total_tokens=24))) as send:
            assert c.chat(MSG) == "ok"
            assert 0 < json.loads(send.call_args.args[0].data)["max_tokens"] < 500
            assert c.chat([{"role":"user","content":"x"*600}]) == ""
            assert c.remaining() == 0 and c.calls_used == send.call_count == 1
            assert g.audit(674)["stopped"]
    assert active.get() is None

@pytest.mark.parametrize("usage", [{},dict(prompt_tokens=10,completion_tokens=2,total_tokens=13),
                                    dict(prompt_tokens=10,completion_tokens=999,total_tokens=1009)])
def test_usage_failure(usage):
    with patch("urllib.request.urlopen", return_value=reply(usage)) as send:
        with pytest.raises(AccountingError), budget_job({"dev_token_limit":500}, "BASE"):
            client().chat(MSG)
        assert send.call_count == 1 and active.get() is None

def test_external_agent_not_silently_counted():
    with pytest.raises(AccountingError), budget_job({"dev_token_limit":500}, "B6_deepseek_harness"):
        pytest.fail()

def test_timeout_not_retried():
    with patch("urllib.request.urlopen", side_effect=TimeoutError) as send:
        with pytest.raises(AccountingError), budget_job({"dev_token_limit":500}, "BASE"):
            client().chat(MSG)
        assert send.call_count == 1


def test_v4_dev_guard():
    from deepseek_meter import ROOT, estimate
    if not (ROOT/"tokenizer.json").exists():
        pytest.skip("Install pinned tokenizer using deepseek_meter.py first")
    m = [{"role":"user","content":"Reply OK"}]
    body = dict(messages=m,model="DeepSeek",max_tokens=5000)
    assert estimate(body) == 6
    tool = dict(type="function", function=dict(name="lookup", description="Look up the sum",
                parameters={"type":"object","properties":{"x":{"type":"integer"}}}))
    assert estimate(dict(body,tools=[tool])) > 6
    with budget_job({"dev_token_limit":1000,"dev_estimator":"dsv4_chat_margin_v1"},"BASE") as g:
        assert g.admit(body)
        assert body["max_tokens"] == 1000 - 7 - 256 - 16
        g.settle(dict(prompt_tokens=6,completion_tokens=2,total_tokens=8))
        assert g.audit(8)["events"][0]["estimated_prompt"] == 6


def test_unsupported_estimator_and_model():
    with pytest.raises(ValueError), budget_job({"dev_token_limit":100,"dev_estimator":"typo"}, "BASE"):
        pass
    with pytest.raises(AccountingError), budget_job({"dev_token_limit":100,"dev_estimator":"dsv4_chat_margin_v1"}, "BASE") as g:
        g.admit(dict(messages=MSG,model="other",max_tokens=32))


def test_csu_calibration():
    from calibrate_csu import cases
    from deepseek_meter import ROOT
    from token_guard import Guard
    if not (ROOT/"tokenizer.json").exists():
        pytest.skip("pinned tokenizer not installed")
    # CSU, five synthetic requests. Each history variant adds 482 input tokens.
    actual = {"plain":43, "short":360, "history":842, "code":2167, "mixed":2649}
    for name, case in cases():
        g = Guard(4000, estimator="dsv4_chat_margin_v2")
        body = dict(model="DeepSeek", max_tokens=4000, **case)
        assert g.admit(body)
        prompt = actual[name]
        assert prompt + body["max_tokens"] <= g.limit
        assert abs(g.details["estimated_prompt"] - prompt) <= 26
        g.settle(dict(prompt_tokens=prompt, completion_tokens=3, total_tokens=prompt+3))
        assert g.audit(prompt+3)["observed_total"] == prompt+3
    g = Guard(1000, estimator="dsv4_chat_margin_v2")
    assert not g.admit(dict(model="DeepSeek", max_tokens=4000, **dict(cases())["history"]))


def test_csu_reasoning_alias():
    from calibrate_csu import cases
    from deepseek_meter import ROOT
    from token_guard import Guard
    if not (ROOT/"tokenizer.json").exists():
        pytest.skip("pinned tokenizer not installed")
    for key in ("reasoning", "reasoning_content"):
        case = dict(cases())["history"]
        assistant = case["messages"][1]
        assistant[key] = assistant.pop("reasoning_content")
        g = Guard(4000, estimator="dsv4_chat_margin_v3")
        assert g.admit(dict(model="DeepSeek", max_tokens=8, **case))
        assert abs(g.details["estimated_prompt"] - 842) <= 26
        g.settle(dict(prompt_tokens=842, completion_tokens=3, total_tokens=845))
        assert g.audit(845)["observed_total"] == 845

@pytest.mark.parametrize("reason,expected", [("length","length"),("stop","stop"),("unexpected","unknown")])
def test_finish_reason_separate_from_cap(reason,expected):
    with budget_job({"dev_token_limit":1000},"BASE") as g:
        assert g.admit(dict(messages=MSG,max_tokens=4))
        g.settle(dict(prompt_tokens=20,completion_tokens=4,total_tokens=24))
        g.note_finish({"choices":[{"finish_reason":reason}]})
        g.note_finish({"choices":[]})
        event=g.audit(24)["events"][0]
        assert event["finish_reason"]==expected and event["at_output_cap"]
