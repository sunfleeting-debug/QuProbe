"""Separate exploratory arms for the indexed-finiteness diagnostic."""
from dev_return_extension import (sys,ROOT,read,sha,send,hashes,atomic_text,atomic_json,digest,Path,
    run_p3_qsemcov,BudgetedLLMClient,BASE_URL,GENERIC,build_feedback,ThreadPoolExecutor,json)
from unittest.mock import patch
from indexed_return_probe import instrument
from dataclasses import asdict
from sandbox_runner import run_test_in_sandbox

ARMS=('generic','on','off')
def replay(arm,response=None):
    class Captured(Exception):pass
    def chat(client,msgs):
        assert not client.calls_used and client.seed==42 and client.max_calls==1
        if arm=='generic':msgs[1]['content']+='\n'+GENERIC
        if response is None:raise Captured(msgs)
        assert digest(msgs)==response['request']==plan['jobs'][arm]['request']
        client.calls_used=1
        client.prompt_tokens=response['stats']['prompt_tokens']
        client.completion_tokens=response['stats']['completion_tokens']
        client.returned_models.update(response['stats']['returned_models'])
        return response['text']
    opts=dict(mod,dev_one_attempt=True,dev_return_probe=True,dev_reuse_merge=True,dev_return_feedback=arm=='on')
    with patch('return_probe.instrument',instrument),patch.object(BudgetedLLMClient,'chat',chat):
        try:code,h=run_p3_qsemcov(opts,base,BASE_URL,'','DeepSeek',p3_budget=1)
        except Captured as e:return e.args[0]
    pre=h['qsemcov_logs'][0]
    assert pre['return_candidate']==plan['hint'] and h['total_tokens']==response['audit']['used']
    pre['prompt_sha256']=__import__('hashlib').sha256(read(root/arm/'messages.json')[1]['content'].encode()).hexdigest()
    h.update(base_hash=plan['base'],audit=response['audit'],remaining=build_feedback(h['qsemcov_logs'][-1]['return_probe']))
    atomic_text(root/arm/'suite.py',code)
    atomic_json(root/arm/'generation.json',h)
    print(arm,'replayed',bool(h['remaining']),flush=True)

def prepare():
    from quantum_mutator import generate_mutants
    assert [k for k,v in screen.items() if v['eligible']]==['qutip']
    assert sha(src/'suite.py')==screen['qutip']['suite']
    check=run_test_in_sandbox(base['base_code'],Path(mod['module_path']),Path(mod['target_python']),rerun_count=1,timeout_sec=120)
    assert check.verdict=='VALID_PASS'
    base['base_cov_pct']=check.valid_line_coverage_pct
    atomic_json(root/'base.json',base)
    mutants=generate_mutants(mod['module_path'],max_quantum=5,max_classical=5,seed=2026)
    atomic_json(root/'dev_mutants.json',[asdict(x) for x in mutants])
    off=replay('off')
    plan=dict(jobs={},base=sha(root/'base.json'),source=sha(mod['module_path']),hint=screen['qutip']['hint'],
          script=sha(__file__),indexed=sha('indexed_return_probe.py'),hashes=hashes(),pool=sha(root/'dev_mutants.json'),
          common=digest(off),seed=42,temperature=0,cap=16384,eqgate=True,primary='quantum detected, on vs generic')
    assert GENERIC in plan['hint']
    for arm in ARMS:
        msgs=[dict(m) for m in off]
        if arm!='off':msgs[1]['content']+='\n'+(GENERIC if arm=='generic' else plan['hint'])
        atomic_json(root/arm/'messages.json',msgs)
        plan['jobs'][arm]=dict(request=digest(msgs),mod=mod,initial=base['base_meta']['total_tokens'])
    atomic_json(root/'plan.json',plan)
    print('frozen',root)

def grade(arm):
    from quantum_mutator import MutantSpec
    from exp2_grading import grade_test_suite
    assert sha(root/'dev_mutants.json')==plan['pool']
    mutants=[MutantSpec(**x) for x in read(root/'dev_mutants.json')]
    m=dict(mod,frozen_mutants_total=len(mutants),frozen_mutants_quantum=sum(x.family=='QUANTUM' for x in mutants),
           frozen_mutants_classical=sum(x.family=='CLASSICAL' for x in mutants))
    d=root/arm
    g=grade_test_suite((d/'suite.py').read_text(encoding='utf8'),m,mutants)
    atomic_json(d/'score.json',json.loads(json.dumps(g,default=list)))
    print(arm,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

if __name__=='__main__':
    action,name,*args=sys.argv[1:]
    parent=ROOT/name
    assert parent.resolve().parent==ROOT.resolve() and name.startswith('return_extension_')
    root=parent/'posthoc_indexed'/'triad'
    screen=read(parent/'posthoc_indexed/screen.json')
    src=parent/'qutip'
    mod=read(parent/'plan.json')['jobs']['qutip']['mod']
    if action=='--prepare':
        root.mkdir()
        base=read(src/'state.json')
        prepare()
    else:
        plan=read(root/'plan.json')
        assert plan['hashes']==hashes() and plan['script']==sha(__file__) and plan['indexed']==sha('indexed_return_probe.py')
        assert plan['source']==sha(mod['module_path']) and plan['base']==sha(root/'base.json')
        base=read(root/'base.json')
        if action=='--send':
            assert all(not (root/a/'started').exists() for a in ARMS)
            with ThreadPoolExecutor(3) as pool:list(pool.map(lambda a:send(root,a),ARMS))
        elif action=='--replay':
            for a in args or ARMS:
                assert a in ARMS
                replay(a,read(root/a/'response.json'))
        elif action=='--score':
            assert all((root/a/'suite.py').is_file() for a in ARMS)
            with ThreadPoolExecutor(2) as pool:list(pool.map(grade,ARMS))
