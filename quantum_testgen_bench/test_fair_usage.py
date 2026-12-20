import sys
from pathlib import Path
from fair_archive import Archive,current,save_full,usage
from fair_task import run_guarded,read,FULL
from token_guard import budget_job
import pytest

def admit(g):
    assert g.admit(dict(messages=[dict(role="user",content="example")],max_tokens=50))

def settle(g):
    g.settle(dict(prompt_tokens=12,completion_tokens=5,total_tokens=17))

@pytest.mark.parametrize("method",[FULL,"B5_swe_agent","B6_deepseek_harness"])
def test_usage(tmp_path,method):
    archive=Archive(tmp_path,"d"*32)
    assert usage(archive)["total_tokens"] is None
    token=current.set(archive)
    try:
        with budget_job({"dev_token_limit":400000},method,17,relayed=method!=FULL) as g:
            admit(g)
            assert usage(archive)["total_tokens"] is None
            assert usage(archive)["settled"]==17
            settle(g)
            assert usage(archive)["total_tokens"]==34
    finally:
        current.reset(token)

@pytest.mark.skipif(sys.platform!="win32",reason="job object")
def test_interrupt(tmp_path):
    task=dict(method=FULL,trial="a"*32,seconds=6)
    result=run_guarded(task,tmp_path,[sys.executable,__file__,str(tmp_path)])
    assert result["status"]=="timeout"
    record=read(tmp_path/"recovery.json")
    assert "test_second" in record["candidate"]["code"]
    assert record["usage"]["total_tokens"] is None
    assert record["usage"]["settled"]==17
    assert record["usage"]["pending"] and not record["eligible_for_score"]

if __name__=="__main__":
    import time
    current.set(Archive(Path(sys.argv[1]),"a"*32))
    mod={"dev_token_limit":400000}
    with budget_job(mod,"BASE") as g:
        admit(g)
        settle(g)
        save_full(code="def test_first(): pass")
    with budget_job(mod,FULL,17) as g:
        save_full(["def test_first(): pass","def test_second(): pass"])
        admit(g)
        time.sleep(60)
