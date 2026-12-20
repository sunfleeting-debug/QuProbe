import sys, time, json, subprocess, hashlib, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from run_dev_paired import read,ROOT
from exp2_run_store import atomic_json,atomic_text
from dev_mechanism_replay import SRC, MODS, run_qsemcov
from action_focus import action_hints
sources={m["module_import"]:Path(m["module_path"]).read_text(encoding="utf8") for m in MODS}
base=ROOT/'mechanism_replay_20261219_125723'
with (base/'sites.csv').open(encoding='utf-8-sig') as f:
    candidates=[dict(module=r['module'],suite_sha256=r['suite']) for r in csv.DictReader(f)
                if r['arm']=='BASE' and action_hints(read(base/'BASE'/(r['module']+'.json')),sources[r['module']])]
assert len(candidates)==8
folders=[SRC.parent]*len(candidates)
def worker(i,arm,root):
    from token_guard import budget_job
    from run_exp2_eval import run_p3_qsemcov,load_env
    f=folders[i]
    mod,=[m.copy() for m in MODS if m['module_import']==candidates[i]['module']]
    mod.update(dev_phase_focus=True,dev_action_focus=arm=='on',dev_observation_pair=True,dev_one_attempt=True,dev_reuse_merge=True)
    assert mod['dev_token_limit']==400000 and mod['dev_estimator']=='dsv4_chat_margin_v3'
    n=mod['module_import']
    d=root/n/arm
    d.mkdir(parents=True)
    state=read(f/'runs_deepseek'/'BASE'/(n+'.state.json'))
    assert hashlib.sha256(state['base_code'].encode()).hexdigest()==candidates[i]['suite_sha256']
    env=load_env(Path(__file__).with_name('.env'))
    assert env['OPENAI_BASE_URL']=='https://api.chat.csu.edu.cn/v1'
    with budget_job(mod,'QSemCov_Full',state['base_meta']['total_tokens']) as guard:
        try:
            code,h=run_p3_qsemcov(mod,state,env['OPENAI_BASE_URL'],env['OPENAI_API_KEY'],'DeepSeek',p3_budget=2,enable_qsemcov=True,enable_equiv_gate=True)
            h['audit']=guard.audit(h['total_tokens'])
            h['base_hash']=state['generation_sha256']
            atomic_text(d/'suite.py',code)
            atomic_json(d/'generation.json',h)
        finally:
            atomic_json(d/'usage.json',dict(events=guard.events,violations=guard.violations,total=guard.observed_total))
    assert h['p3_calls_used']==2 and not h['llm_error_count']
    print(n,arm,'generated',h['p3_tokens'],flush=True)
    trace=run_qsemcov(code,n,Path(mod['module_path']),Path(mod['target_python']),timeout_sec=180)
    atomic_json(d/'trace.json',trace)
    from exp2_grading import grade_test_suite
    from quantum_mutator import MutantSpec
    g=grade_test_suite(code,mod,[MutantSpec(**x) for x in read(f/'exp2_frozen_mutants.json')[n]])
    atomic_json(d/'score.json',json.loads(json.dumps(g,default=list)))
    print(n,arm,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)
    from equiv_fp_eval import evaluate_equiv_fp
    eq=evaluate_equiv_fp(code,n,Path(mod["target_python"]),override_file=mod["module_path"])
    atomic_json(d/'eq.json',json.loads(json.dumps(eq,default=list)))
def launch(job):
    return subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker',*map(str,job)],timeout=1800).returncode
def pair(jobs):
    return [launch(job) for job in jobs]
if __name__=='__main__':
    if sys.argv[1:] in (['--live'],['--check']):
        for c in candidates:
            n=c['module']
            state=read(SRC/'BASE'/(n+'.state.json'))
            assert hashlib.sha256(state['base_code'].encode()).hexdigest()==c['suite_sha256']
            assert len(read(SRC.parent/'exp2_frozen_mutants.json')[n])==20
            print(n,state['base_meta']['total_tokens'])
        if sys.argv[1:]==['--check']:sys.exit(0)
        subprocess.run([sys.executable,'fair_access.py'],check=True)
        root=ROOT/time.strftime('action_pair_%Y%m%d_%H%M%S')
        root.mkdir()
        print(root,flush=True)
        jobs=[(i,a,root) for i in range(len(candidates)) for a in (['on','off'] if i%2 else ['off','on'])]
        atomic_json(root/'plan.json',dict(candidates=candidates,calls=2,limit=400000,jobs=[[i,a] for i,a,_ in jobs],sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['action_pair.py','phase_focus.py','action_focus.py','run_exp2_eval.py','qsemcov.py','token_guard.py']}))
        with ThreadPoolExecutor(3) as pool:
            codes=list(pool.map(pair, [jobs[i:i+2] for i in range(0,len(jobs),2)]))
        atomic_json(root/'exit.json',codes)
        print(codes)
    elif len(sys.argv)==5 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
