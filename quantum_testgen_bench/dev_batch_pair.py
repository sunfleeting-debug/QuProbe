from dev_observation import *
from token_guard import budget_job
from run_exp2_eval import run_p3_qsemcov,load_env
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec

def worker(root,arm):
    folder=folders[3]
    m,=read(folder/'exp2_manifest.json')['quantum_modules']
    m.update(dev_batch_probe=True,dev_batch_feedback=arm=='on',dev_reuse_merge=True,dev_one_attempt=True)
    n=m['module_import']
    base=read(folder/'runs_deepseek'/'BASE'/(n+'.state.json'))
    d=root/arm
    d.mkdir()
    env=load_env(Path('.env'))
    assert env['OPENAI_BASE_URL']=='https://api.chat.csu.edu.cn/v1'
    with budget_job(m,'QSemCov_Full',base['base_meta']['total_tokens']) as guard:
        try:
            code,h=run_p3_qsemcov(m,base,env['OPENAI_BASE_URL'],env['OPENAI_API_KEY'],'DeepSeek',p3_budget=1)
            h['base_hash']=base['generation_sha256']
            h['audit']=guard.audit(h['total_tokens'])
            atomic_text(d/'suite.py',code)
            atomic_json(d/'generation.json',h)
        finally:
            atomic_json(d/'usage.json',dict(events=guard.events,violations=guard.violations,total=guard.observed_total))
    assert h['p3_calls_used']==1 and not h['llm_error_count']
    print(arm,h['p3_tokens'],h['qsemcov_logs'][-1]['batch_oracle'],flush=True)
    g=grade_test_suite(code,m,[MutantSpec(**x) for x in read(folder/'exp2_frozen_mutants.json')[n]])
    atomic_json(d/'score.json',json.loads(json.dumps(g,default=list)))
    print(arm,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

if __name__=='__main__' and sys.argv[1:]==['--live']:
    root=ROOT/time.strftime('batch_pair_%Y%m%d_%H%M%S')
    root.mkdir()
    print(root,flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda a:worker(root,a),['off','on']))
