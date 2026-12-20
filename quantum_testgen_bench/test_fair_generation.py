from contextlib import nullcontext
import pytest
import run_exp2_eval as runner
import exp2_grading as grade

def test_no_external_scores_during_full(tmp_path, monkeypatch):
    source=tmp_path/"example.py"
    source.write_text("x=1")
    mod=dict(module_import="example",module_path=str(source),target_python="python")
    calls=[]
    monkeypatch.setattr(runner,"_job_freeze",lambda *a,**k:"id")
    monkeypatch.setattr(runner,"_existing_generation",lambda *a:None)
    monkeypatch.setattr(runner,"_grade_checkpoint",lambda *a:pytest.fail("external scoring"))
    monkeypatch.setattr(runner,"budget_job",lambda *a,**k:nullcontext(None))
    monkeypatch.setattr(runner,"_generate_base",lambda *a:("pass",{},{}))
    monkeypatch.setattr(runner,"_generation_outage",lambda *a:False)
    monkeypatch.setattr(runner,"_known_token_usage",lambda *a:True)
    def checkpoint(root,arm,mi,codes,*args,**kwargs):
        calls.append(arm)
        runner.store.atomic_json(runner.store.path_for(root,arm,mi,".generated.json"),{})
        return dict(codes=codes,base_state=kwargs.get('state',{}),sha256="base")
    monkeypatch.setattr(runner.store,"checkpoint",checkpoint)
    monkeypatch.setattr(grade,"measure_generation_coverage",lambda *a:dict(valid_line_coverage_pct=71.25))
    def full(mod,state,*a,**k):
        assert state["base_cov_pct"]==71.25
        return "pass",{}
    monkeypatch.setattr(runner,"run_p3_qsemcov",full)
    def run():
        return runner.run_one_exp2("QSemCov_Full",mod,[],tmp_path,"","","",generation_only=True)
    assert run()==[]
    assert calls==["BASE","QSemCov_Full"]
    with pytest.raises(runner.store.InvalidCache,match="fresh checkpoints"):
        run()
