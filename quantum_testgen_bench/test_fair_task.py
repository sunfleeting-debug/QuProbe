import pytest
import fair_task as task

@pytest.mark.parametrize("status",["timeout","failed","completed"])
def test_score_only_after_completion(tmp_path,monkeypatch,status):
    monkeypatch.setattr(task,"ROOT",tmp_path)
    calls=[]
    def supervise(cmd,seconds):
        assert seconds==1800 and cmd[-1]=="generate"
        calls.append("generate")
        return dict(status=status)
    monkeypatch.setattr(task,"supervise",supervise)
    monkeypatch.setattr(task.subprocess,"run",lambda cmd,check:calls.append(cmd[-1]))
    params=dict(seconds=1800)
    if status=="completed":
        task.launch(params)
        assert calls==["generate","score"]
    else:
        with pytest.raises(RuntimeError,match=status):
            task.launch(params)
        assert calls==["generate"]
    assert task.read(next(tmp_path.glob("*/timing.json")))["status"]==status
