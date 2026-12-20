import sys, time, json, subprocess, hashlib, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from run_dev_paired import read,ROOT
from exp2_run_store import atomic_json,atomic_text
folders=[ROOT/x for x in ['exp2_dev400_qiskit_20261217_141650','exp2_dev_agents400_v3_20261217_133313','exp2_dev400_cirq_20261217_141823','exp2_dev400_pennylane_20261217_142548']]
def worker(i,arm,root):
    from token_guard import budget_job
    from run_exp2_eval import run_p3_qsemcov,load_env
    f=folders[i]
    mod,=read(f/'exp2_manifest.json')['quantum_modules']
    mod.update(dev_observation_pair=True,dev_one_attempt=True,dev_reuse_merge=True)
    assert mod['dev_token_limit']==400000 and mod['dev_estimator']=='dsv4_chat_margin_v3'
    n=mod['module_import']
    d=root/mod['framework']/arm
    d.mkdir(parents=True)
    state=read(f/'runs_deepseek'/'BASE'/(n+'.state.json'))
    env=load_env(Path(__file__).with_name('.env'))
    assert env['OPENAI_BASE_URL']=='https://api.chat.csu.edu.cn/v1'
    with budget_job(mod,'QSemCov_Full',state['base_meta']['total_tokens']) as guard:
        try:
            code,h=run_p3_qsemcov(mod,state,env['OPENAI_BASE_URL'],env['OPENAI_API_KEY'],'DeepSeek',p3_budget=2,enable_qsemcov=arm=='on')
            h['audit']=guard.audit(h['total_tokens'])
            h['base_hash']=state['generation_sha256']
            atomic_text(d/'suite.py',code)
            atomic_json(d/'generation.json',h)
        finally:
            atomic_json(d/'usage.json',dict(events=guard.events,violations=guard.violations,total=guard.observed_total))
    assert h['p3_calls_used']==2 and not h['llm_error_count']
    print(n,arm,'generated',h['p3_tokens'],flush=True)
    from exp2_grading import grade_test_suite
    from quantum_mutator import MutantSpec
    g=grade_test_suite(code,mod,[MutantSpec(**x) for x in read(f/'exp2_frozen_mutants.json')[n]])
    atomic_json(d/'score.json',json.loads(json.dumps(g,default=list)))
    print(n,arm,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)
def launch(job):
    return subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker',*map(str,job)],timeout=1800).returncode
if __name__=='__main__':
    if sys.argv[1:]==['--live']:
        root=ROOT/time.strftime('dev_observation_%Y%m%d_%H%M%S')
        root.mkdir()
        print(root,flush=True)
        jobs=[(i,a,root) for i in range(4) for a in (['on','off'] if i%2 else ['off','on'])]
        atomic_json(root/'plan.json',dict(folders=[p.name for p in folders],calls=2,limit=400000,jobs=[[i,a] for i,a,_ in jobs],sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['dev_observation.py','run_exp2_eval.py','qsemcov.py','token_guard.py']}))
        with ThreadPoolExecutor(3) as pool:
            codes=list(pool.map(launch,jobs))
        print(codes)
    elif len(sys.argv)==5 and sys.argv[1]=='--worker':
        worker(int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
