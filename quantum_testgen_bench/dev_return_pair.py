"""One fixed BASE, two requests, deterministic offline preparation and replay."""
import json, sys, time, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dev_observation import ROOT,folders,read,atomic_json,atomic_text
from run_exp2_eval import run_p3_qsemcov,BudgetedLLMClient,load_env
from token_guard import budget_job
from return_feedback import build_feedback

ARMS=('off','on')
FOLDER=folders[3]
BASE_URL='https://api.chat.csu.edu.cn/v1'
MOD,=read(FOLDER/'exp2_manifest.json')['quantum_modules']
NAME=MOD['module_import']
STATE=FOLDER/'runs_deepseek'/'BASE'/(NAME+'.state.json')
BASE=read(STATE)
CHECK=[Path(p) for p in [__file__,'run_exp2_eval.py','run_phase3_baselines.py','return_feedback.py',
       'return_probe.py','qsemcov.py','exp2_grading.py','token_guard.py','deepseek_meter.py',MOD['module_path']]]
CHECK.extend([STATE,FOLDER/'exp2_manifest.json'])
def hashes():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in CHECK}

def digest(msg):
    return hashlib.sha256(json.dumps(msg,sort_keys=True).encode()).hexdigest()

def config(arm):
    return dict(MOD,dev_return_probe=True,dev_return_feedback=arm=='on',dev_one_attempt=True,dev_reuse_merge=True)

def prepare(root):
    class Captured(Exception):pass
    orig=BudgetedLLMClient.chat
    data={}
    try:
        for arm in ARMS:
            def capture(client,messages):
                assert client.max_calls==1 and client.temperature==0 and client.seed==42
                data[arm]=messages
                raise Captured
            BudgetedLLMClient.chat=capture
            try:run_p3_qsemcov(config(arm),BASE,BASE_URL,'','DeepSeek',p3_budget=1)
            except Captured:pass
            assert arm in data
    finally:
        BudgetedLLMClient.chat=orig
    a,b=data['off'],data['on']
    assert len(a)==len(b)==2 and a[0]==b[0] and a[1]['role']==b[1]['role']=='user'
    common=a[1]['content']
    assert b[1]['content'].startswith(common+'\nAdditional observed return-value gaps')
    note=b[1]['content'][len(common)+1:]
    print(note,flush=True)
    assert MOD['dev_token_limit']==400000 and MOD['dev_estimator']=='dsv4_chat_margin_v3'
    for arm in ARMS:atomic_json(root/arm/'messages.json',data[arm])
    atomic_json(root/'plan.json',dict(module=NAME,base_hash=BASE['generation_sha256'],
        calls=1,seed=42,temperature=0,cap=16384,token_limit=400000,model='DeepSeek',
        eqgate=True,feedback=note,requests={k:digest(v) for k,v in data.items()},hashes=hashes(),
        primary='fixed quantum count',secondary=['total detected','coverage','usage','return feedback remaining']))
    print('Ready for two requests.',flush=True)

def send(root,arm):
    d=root/arm
    plan=read(root/'plan.json')
    messages=read(d/'messages.json')
    assert plan['requests'][arm]==digest(messages)
    env=load_env(Path('.env'))
    assert env['OPENAI_BASE_URL']==BASE_URL
    llm=BudgetedLLMClient(BASE_URL,env['OPENAI_API_KEY'],'DeepSeek',max_calls=1,temperature=0,seed=42)
    initial=BASE['base_meta']['total_tokens']
    (d/'started').touch(exist_ok=False)
    with budget_job(MOD,'QSemCov_Full',initial) as guard:
        try:
            response=llm.chat(messages)
            audit=guard.audit(initial+llm.prompt_tokens+llm.completion_tokens)
            assert llm.calls_used==1 and len(guard.events)==1 and not guard.violations
            atomic_json(d/'response.json',dict(text=response,stats=llm.stats(),audit=audit,request=digest(messages)))
            print(arm,'charged',llm.prompt_tokens,llm.completion_tokens,flush=True)
        finally:
            atomic_json(d/'usage.json',dict(events=guard.events,violations=guard.violations,total=guard.observed_total))

def replay(root,arm):
    d=root/arm
    plan=read(root/'plan.json')
    response=read(d/'response.json')
    def offline(client,messages):
        assert digest(messages)==response['request']==plan['requests'][arm]
        assert client.calls_used==0
        client.calls_used=1
        client.prompt_tokens=response['stats']['prompt_tokens']
        client.completion_tokens=response['stats']['completion_tokens']
        client.returned_models.update(response['stats']['returned_models'])
        return response['text']
    orig=BudgetedLLMClient.chat
    BudgetedLLMClient.chat=offline
    try:
        code,h=run_p3_qsemcov(config(arm),BASE,BASE_URL,'','DeepSeek',p3_budget=1)
    finally:BudgetedLLMClient.chat=orig
    assert h['p3_calls_used']==1 and h['total_tokens']==response['audit']['used']
    assert h['qsemcov_logs'][0]['return_candidate']==plan['feedback']
    h.update(base_hash=BASE['generation_sha256'],audit=response['audit'],offline_generation_replay=True,
             remaining=build_feedback(h['qsemcov_logs'][-1]['return_probe']))
    atomic_text(d/'suite.py',code)
    atomic_json(d/'generation.json',h)
    print('replayed',arm,'remaining',bool(h['remaining']),flush=True)

def grade(root,arm):
    from exp2_grading import grade_test_suite
    from quantum_mutator import MutantSpec
    d=root/arm
    mutants=read(FOLDER/'exp2_frozen_mutants.json')[NAME]
    assert len(mutants)==MOD['frozen_mutants_total']
    g=grade_test_suite((d/'suite.py').read_text(encoding='utf8'),MOD,[MutantSpec(**x) for x in mutants])
    atomic_json(d/'score.json',json.loads(json.dumps(g,default=list)))
    print(arm,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='--prepare':
        root=ROOT/time.strftime('return_pair_%Y%m%d_%H%M%S')
        root.mkdir()
        print(root,flush=True)
        prepare(root)
    else:
        root=ROOT/sys.argv[2]
        assert root.resolve().parent==ROOT.resolve() and root.name.startswith('return_pair_')
        assert hashes()==read(root/'plan.json')['hashes']
        if action=='--send':
            assert all(not (root/a/'started').exists() for a in ARMS)
            with ThreadPoolExecutor(2) as pool:list(pool.map(lambda a:send(root,a),ARMS))
        elif action=='--replay':
            for arm in ARMS:
                if not (root/arm/'generation.json').exists():replay(root,arm)
        elif action=='--score':
            assert all((root/a/'generation.json').is_file() for a in ARMS)
            with ThreadPoolExecutor(2) as pool:list(pool.map(lambda a:grade(root,a),ARMS))
        else:raise ValueError(action)
