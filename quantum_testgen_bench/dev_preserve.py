"""Two independent refinements of a common BASE, with the generic branch retained."""
import ast,sys,time,csv,json
from unittest.mock import patch
from dev_return_extension import (ROOT,OLD,MOD,FOLDER,NAME,BASE,Path,read,atomic_text,atomic_json,sha,digest,
    run_p3_qsemcov,BudgetedLLMClient,BASE_URL,hashes,ThreadPoolExecutor)
from token_guard import budget_job
from run_exp2_eval import load_env
from fair_harness import merge_test_snippets_safe
from indexed_return_probe import instrument
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec

ext=ROOT/'return_extension_20261217_194056'
tri=ext/'posthoc_indexed/triad'
sources={'qutip':(tri/'generic',tri,1),'pennylane':(ext/'generic',OLD,4)}
suffix='Keep the entire answer concise. Write at most 12 new standalone tests and finish the Python code block. Do not include explanations.'
def prepare(root):
    assert hashes()==read(OLD/'plan.json')['hashes']
    plan=dict(script=sha(__file__),index=sha('indexed_return_probe.py'),merge=sha('fair_harness.py'),hashes=hashes(),
        primary='fresh on minus fresh off quantum count; compare classical and total; retain all including truncations',
        shared='same saved generic and BASE per module; charge both plus second request',seed=42,cap=16384,temperature=0,
        jobs={},records={})
    for fw,(generic,src,count) in sources.items():
        mod=MOD if fw=='pennylane' else read(tri/'plan.json')['jobs']['on']['mod']
        base=BASE if fw=='pennylane' else read(tri/'base.json')
        ids=[generic,src/'on',src/'off']
        identity={read(d/'generation.json')['base_hash'] for d in ids}
        assert len(identity)==1
        for d in ids:
            for f in ['suite.py','generation.json','response.json','messages.json']:
                plan['records'][str(d/f)]=sha(d/f)
        a,b=[read(src/k/'messages.json') for k in ['off','on']]
        assert a[0]==b[0] and b[1]['content'].startswith(a[1]['content']+'\nAdditional observed')
        for arm,msg in zip(('off','on'),(a,b)):
            msg[1]['content']+='\n'+suffix
            key=fw+'_'+arm
            initial=base['base_meta']['total_tokens']+read(generic/'response.json')['stats']['total_tokens']
            plan['jobs'][key]=dict(mod=mod,initial=initial,request=digest(msg),source=sha(mod['module_path']))
            atomic_json(root/key/'messages.json',msg)
    atomic_json(root/'plan.json',plan)
    print(root,flush=True)

def send(key):
    job=plan['jobs'][key]
    d=root/key
    msgs=read(d/'messages.json')
    assert digest(msgs)==job['request']
    env=load_env(Path('.env'))
    assert env['OPENAI_BASE_URL']==BASE_URL
    client=BudgetedLLMClient(BASE_URL,env['OPENAI_API_KEY'],'DeepSeek',max_calls=1,temperature=0,seed=42)
    (d/'started').touch(exist_ok=False)
    with budget_job(job['mod'],'QSemCov_Full',job['initial']) as guard:
        try:
            text=client.chat(msgs)
            audit=guard.audit(job['initial']+client.prompt_tokens+client.completion_tokens)
            assert len(guard.events)==client.calls_used==1 and guard.events[0]['cap']==16384
            atomic_json(d/'response.json',dict(text=text,stats=client.stats(),audit=audit,request=digest(msgs)))
            print(key,client.stats()['total_tokens'],flush=True)
        finally:atomic_json(d/'usage.json',dict(events=guard.events,violations=guard.violations,total=guard.observed_total))

def harvest(key):
    fw,arm=key.split('_')
    d=root/key
    job=plan['jobs'][key]
    r=read(d/'response.json')
    def replay(client,msgs):
        msgs[1]['content']+='\n'+suffix
        assert digest(msgs)==r['request']==job['request'] and client.calls_used==0
        client.calls_used=1
        client.prompt_tokens=r['stats']['prompt_tokens']
        client.completion_tokens=r['stats']['completion_tokens']
        client.returned_models.update(r['stats']['returned_models'])
        return r['text']
    opts=dict(job['mod'],dev_one_attempt=True,dev_return_probe=True,dev_reuse_merge=True,dev_return_feedback=arm=='on')
    state=BASE if fw=='pennylane' else read(tri/'base.json')
    with patch.object(BudgetedLLMClient,'chat',replay),patch('return_probe.instrument',instrument):
        code,h=run_p3_qsemcov(opts,state,BASE_URL,'','DeepSeek',p3_budget=1)
    assert h['p3_tokens']==r['stats']['total_tokens'] and h['enable_equiv_gate']
    h.update(actual_messages_digest=r['request'],offline_replay=True)
    atomic_json(d/'generation.json',h)
    atomic_text(d/'single.py',code)
    print(key,'harvested',h['candidate_fn_stats']['accepted_fns'],flush=True)

def combine(generic,second,count):
    boundary=f'# === Segment {count} ==='
    prefix,sep,_=generic.partition(boundary)
    assert sep
    head,_,extra=second.partition(boundary)
    assert prefix.strip()==head.strip()
    if not extra.strip():return generic
    merged=merge_test_snippets_safe([generic,extra])
    def tests(s):
        return [x.name for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name.startswith('test_')]
    assert len(set(tests(merged)))==len(tests(generic))+len(tests(extra))
    return merged

def build(key):
    fw,arm=key.split('_')
    gen,src,n=sources[fw]
    path=root/key/'single.py' if mode=='fresh' else src/arm/'suite.py'
    code=combine((gen/'suite.py').read_text(encoding='utf8'),path.read_text(encoding='utf8'),n)
    atomic_text(root/mode/key/'suite.py',code)

def grade(key):
    fw,arm=key.split('_')
    d=root/mode/key
    if (d/'score.json').exists():return
    mod=plan['jobs'][key]['mod']
    if fw=='qutip':
        assert sha(tri/'dev_mutants.json')==read(tri/'plan.json')['pool']
        pool=read(tri/'dev_mutants.json')
    else:
        f=FOLDER/'exp2_frozen_mutants.json'
        assert sha(f)==read(OLD/'checksums.json')[str(f.relative_to(ROOT))]
        pool=read(f)[NAME]
    m=dict(mod,frozen_mutants_total=len(pool),frozen_mutants_quantum=sum(x['family']=='QUANTUM' for x in pool),
           frozen_mutants_classical=sum(x['family']=='CLASSICAL' for x in pool))
    g=grade_test_suite((d/'suite.py').read_text(encoding='utf8'),m,[MutantSpec(**x) for x in pool])
    atomic_json(d/'score.json',json.loads(json.dumps(g,default=list)))
    print(key,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='prepare':
        root=ROOT/time.strftime('preserve_%Y%m%d_%H%M%S')
        root.mkdir()
        prepare(root)
    else:
        root=ROOT/sys.argv[2]
        assert root.resolve().parent==ROOT.resolve() and root.name.startswith('preserve_')
        plan=read(root/'plan.json')
        assert hashes()==plan['hashes'] and sha(__file__)==plan['script'] and sha('indexed_return_probe.py')==plan['index'] and sha('fair_harness.py')==plan['merge']
        assert all(sha(p)==h for p,h in plan['records'].items())
        keys=list(plan['jobs'])
        if action=='send':
            assert not any((root/k/'started').exists() for k in keys)
            with ThreadPoolExecutor(2) as pool:list(pool.map(send,keys))
        elif action=='harvest':
            for k in sys.argv[3:] or keys:
                assert k in keys
                if not (root/k/'single.py').exists():harvest(k)
        elif action in ('fresh','archived'):
            mode=action
            for k in keys:build(k)
            with ThreadPoolExecutor(2) as pool:list(pool.map(grade,keys))
