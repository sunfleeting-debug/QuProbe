"""Offline prepare/replay. Only --send uses the school model endpoint."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib,sys,time,json
from dev_return_pair import (ROOT,BASE,MOD,NAME,FOLDER,BASE_URL,folders,read,atomic_json,atomic_text,
    hashes,digest,BudgetedLLMClient,load_env,budget_job,grade,run_p3_qsemcov,config,build_feedback)
from run_exp2_eval import _generate_base,get_target_module_structure
from return_feedback import groups
from qsemcov import run_qsemcov

OLD=ROOT/'return_pair_20261217_190846'
NEW=['qiskit.quantum_info.states.utils','qutip.solver.countstat','cirq.linalg.transformations','pennylane.math.matrix_manipulation']
GENERIC=('Keep representation checks and add a separate numerical test when the API promises values. '
         'Use a contract-safe independent reference or relation. For batched APIs, check each distinct sample '
         'against its individual result with the corresponding parameters.')
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def module(i):
    old,=read(folders[i]/'exp2_manifest.json')['quantum_modules']
    name=NEW[i]
    assert name.startswith(old['framework']+'.')
    path=Path(old['target_python']).parents[1]/'Lib/site-packages'/(name.replace('.','/')+'.py')
    shape=get_target_module_structure(path)
    return dict(module_import=name,framework=old['framework'],module_path=str(path),target_python=old['target_python'],
                exec_lines=len(shape['executable_lines']),branch_headers=len(shape['branch_header_lines']),
                dev_token_limit=400000,dev_estimator='dsv4_chat_margin_v3')

def capture_base(mod):
    class Seen(Exception):pass
    def capture(client,messages):
        assert client.seed==42 and client.temperature==0 and client.max_calls==1
        raise Seen(messages)
    old=BudgetedLLMClient.chat
    BudgetedLLMClient.chat=capture
    try:
        _generate_base(mod,BASE_URL,'','DeepSeek',1)
    except Seen as exc:return exc.args[0]
    finally:BudgetedLLMClient.chat=old
    raise RuntimeError('missing prompt')

def prepare(root):
    previous=read(OLD/'plan.json')
    assert hashes()==previous['hashes']
    for path,h in read(OLD/'checksums.json').items():
        if path.startswith(OLD.name) or path.endswith('exp2_frozen_mutants.json'):
            assert sha(ROOT/path)==h
    off,on=[read(OLD/a/'messages.json') for a in ['off','on']]
    assert off[0]==on[0] and on[1]['content']==off[1]['content']+'\n'+previous['feedback']
    assert GENERIC in previous['feedback']
    excluded=set()
    for p in [ROOT/'exp2_local_inputs/exp2_manifest.json',Path('cleanroom_holdout_v1/holdout_20q_10c_manifest.json')]:
        excluded.update(m['module_import'] for m in read(p)['quantum_modules'])
    assert not excluded.intersection(NEW)
    jobs={'generic':dict(mod=MOD,initial=BASE['base_meta']['total_tokens'])}
    off[1]['content']+='\n'+GENERIC
    for i in range(4):
        mod=module(i)
        jobs[mod['framework']]=dict(mod=mod,initial=0)
    for k,job in jobs.items():
        messages=off if k=='generic' else capture_base(job['mod'])
        job.update(request=digest(messages),source=sha(job['mod']['module_path']))
        atomic_json(root/k/'messages.json',messages)
    atomic_json(root/'plan.json',dict(old=OLD.name,prior=sha(OLD/'plan.json'),jobs=jobs,hashes=hashes(),
        script=sha(__file__),generic=GENERIC,seed=42,temperature=0,cap=16384,model='DeepSeek',
        rule='One request per job. Generic uses saved BASE and common prompt. Primary contrast on minus generic fixed Q count. '
             'Fresh one-call BASE screening only. Report all, including empty, untracked and no alert. '
             'Only modules with build_feedback output qualify for a separate three-arm follow-up. '
             'Freeze at most five quantum and five classical per eligible new module, seed 2026, before refinement.'))
    print(root,flush=True)

def send(root,key):
    d=root/key
    job=read(root/'plan.json')['jobs'][key]
    msgs=read(d/'messages.json')
    assert digest(msgs)==job['request']
    env=load_env(Path('.env'))
    assert env['OPENAI_BASE_URL']==BASE_URL
    client=BudgetedLLMClient(BASE_URL,env['OPENAI_API_KEY'],'DeepSeek',max_calls=1,temperature=0,seed=42)
    (d/'started').touch(exist_ok=False)
    with budget_job(job['mod'],'QSemCov_Full' if key=='generic' else 'BASE',job['initial']) as guard:
        try:
            answer=client.chat(msgs)
            audit=guard.audit(job['initial']+client.prompt_tokens+client.completion_tokens)
            assert len(guard.events)==client.calls_used==1 and guard.events[0]['cap']==16384
            atomic_json(d/'response.json',dict(text=answer,stats=client.stats(),audit=audit,request=digest(msgs)))
            print(key,'charged',client.prompt_tokens,client.completion_tokens,flush=True)
        finally:
            atomic_json(d/'usage.json',dict(events=guard.events,violations=guard.violations,total=guard.observed_total))

def replay(root,key):
    d=root/key
    job=read(root/'plan.json')['jobs'][key]
    mod=job['mod']
    r=read(d/'response.json')
    assert digest(read(d/'messages.json'))==r['request']==job['request']
    def offline(client,msgs):
        if key=='generic':
            assert msgs==read(OLD/'off/messages.json')
            msgs[1]['content']+='\n'+GENERIC
        assert digest(msgs)==r['request'] and not client.calls_used
        client.calls_used=1
        client.prompt_tokens=r['stats']['prompt_tokens']
        client.completion_tokens=r['stats']['completion_tokens']
        client.returned_models.update(r['stats']['returned_models'])
        return r['text']
    old=BudgetedLLMClient.chat
    BudgetedLLMClient.chat=offline
    try:
        if key=='generic':
            code,h=run_p3_qsemcov(config('off'),BASE,BASE_URL,'','DeepSeek',p3_budget=1)
            pre=h['qsemcov_logs'][0]
            assert pre['return_candidate']==read(OLD/'plan.json')['feedback']
            pre['prompt_sha256']=hashlib.sha256(read(d/'messages.json')[1]['content'].encode()).hexdigest()
            h.update(base_hash=BASE['generation_sha256'],feedback_sent=GENERIC,offline_generation_replay=True,
                     remaining=build_feedback(h['qsemcov_logs'][-1]['return_probe']),audit=r['audit'])
            assert h['total_tokens']==r['audit']['used'] and h['enable_equiv_gate']
            atomic_text(d/'suite.py',code)
            atomic_json(d/'generation.json',h)
            print('generic remaining',bool(h['remaining']),flush=True)
            return
        code,h,state=_generate_base(mod,BASE_URL,'','DeepSeek',1)
    finally:BudgetedLLMClient.chat=old
    assert h['total_tokens']==r['audit']['used']
    atomic_text(d/'suite.py',code)
    atomic_json(d/'state.json',state)
    out=dict(module=mod['module_import'],charged=h['total_tokens'],tests=0,eligible=False)
    if not code.strip():out.update(status='empty')
    else:
        args=(code,mod['module_import'],Path(mod['module_path']),Path(mod['target_python']),180)
        a=run_qsemcov(*args)
        b=run_qsemcov(*args,return_probe=True)
        atomic_json(d/'observations.json',json.loads(json.dumps([a,b],default=list)))
        if a.get('passed') and a['passed']==b.get('passed') and a['obligations']==b['obligations']:
            rows=b['return_probe']
            note=build_feedback(rows)
            out.update(status='ok' if rows else 'untracked',tests=b['passed'],calls=len(rows),
                       contexts=dict(Counter(groups(rows).values())),hint=note,eligible=bool(note))
        else:out.update(status='incomplete')
    atomic_json(d/'screen.json',out)
    print(out,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:
        root=ROOT/time.strftime('return_extension_%Y%m%d_%H%M%S')
        root.mkdir()
        prepare(root)
    else:
        action,folder,*keys=sys.argv[1:]
        root=ROOT/folder
        assert root.resolve().parent==ROOT.resolve() and folder.startswith('return_extension_')
        plan=read(root/'plan.json')
        assert sha(__file__)==plan['script'] and hashes()==plan['hashes'] and sha(OLD/'plan.json')==plan['prior']
        for job in plan['jobs'].values():assert sha(job['mod']['module_path'])==job['source']
        if action=='--send':
            keys=keys or list(plan['jobs'])
            assert all(k in plan['jobs'] and not (root/k/'started').exists() for k in keys)
            with ThreadPoolExecutor(2) as pool:list(pool.map(lambda k:send(root,k),keys))
        elif action=='--replay':
            for k in keys:
                assert k in plan['jobs']
                replay(root,k)
        elif action=='--score':
            grade(root,'generic')
        else:raise ValueError(action)
