"""Prospective two-module validation. Freeze, request, local replay, then grade."""
from dev_return_extension import (ROOT,folders,read,sha,Path,atomic_text,atomic_json,send,capture_base,
    _generate_base,BudgetedLLMClient,run_p3_qsemcov,BASE_URL,GENERIC,digest,get_target_module_structure)
from dev_preserve import suffix,combine
from indexed_return_probe import instrument
from unittest.mock import patch
from sandbox_runner import run_test_in_sandbox
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import sys,json,time,csv

targets={'qutip':'qutip.tomography','cirq':'cirq.linalg.decompositions'}
files=[__file__,'dev_return_extension.py','dev_preserve.py','return_probe.py','indexed_return_probe.py','return_feedback.py',
       'qsemcov.py','run_exp2_eval.py','run_phase3_baselines.py','token_guard.py','exp2_grading.py','fair_harness.py',
       'run_g1_g2_g3_pilot.py','quantum_mutator.py','sandbox_runner.py','deepseek_meter.py']
def freeze(root):
    from quantum_mutator import generate_mutants
    blocked=set()
    for path in [ROOT/'exp2_local_inputs/exp2_manifest.json',Path('cleanroom_holdout_v1/holdout_20q_10c_manifest.json')]:
        blocked.update(m['module_import'] for m in read(path)['quantum_modules'])
    assert not blocked.intersection(targets.values())
    plan=dict(files={p:sha(p) for p in files},jobs={},pools={},seed=42,temperature=0,cap=16384,model='DeepSeek',
        primary='per-module quantum detection difference, on minus off; no quantum denominator means NA',
        protocol='One shared BASE and one shared generic refinement, then independent off/on from BASE with concise suffix. '
            'Cache exactly identical requests when no alert. Charge shared calls in each arm. EqGate active. '
            'Include nontriggers and truncations. No retries. Empty accepted BASE reported separately. '
            'Secondary: generic retention, classical and total, coverage and costs. Pool seed 2026, max 5 per family.')
    for fw,name in targets.items():
        env=read(folders[1 if fw=='qutip' else 2]/'exp2_manifest.json')['quantum_modules'][0]
        py=Path(env['target_python'])
        path=py.parents[1]/'Lib/site-packages'/(name.replace('.','/')+'.py')
        shape=get_target_module_structure(path)
        mod=dict(module_import=name,framework=fw,module_path=str(path),target_python=str(py),
                 exec_lines=len(shape['executable_lines']),branch_headers=len(shape['branch_header_lines']),
                 dev_token_limit=400000,dev_estimator='dsv4_chat_margin_v3')
        pool=root/fw/'pool.json'
        atomic_json(pool,[asdict(m) for m in generate_mutants(path,max_quantum=5,max_classical=5,seed=2026)])
        plan['pools'][fw]=sha(pool)
        msgs=capture_base(mod)
        atomic_json(root/fw/'messages.json',msgs)
        plan['jobs'][fw]=dict(mod=mod,source=sha(path),request=digest(msgs),initial=0)
    atomic_json(root/'plan.json',plan)
    print(root,flush=True)

def chat_from(d,extra=''):
    def replay(client,msgs):
        if extra:msgs[1]['content']+='\n'+extra
        r=read(d/'response.json')
        assert digest(msgs)==r['request']==digest(read(d/'messages.json')) and client.calls_used==0
        client.calls_used=1
        client.prompt_tokens=r['stats']['prompt_tokens']
        client.completion_tokens=r['stats']['completion_tokens']
        client.returned_models.update(r['stats']['returned_models'])
        return r['text']
    return replay

def setup(fw):
    d=root/fw
    mod=plan['jobs'][fw]['mod']
    with patch.object(BudgetedLLMClient,'chat',chat_from(d)):
        code,h,state=_generate_base(mod,BASE_URL,'','DeepSeek',1)
    atomic_text(d/'base.py',code)
    assert h['total_tokens']==read(d/'response.json')['audit']['used']
    if not code.strip():
        atomic_json(d/'empty.json',h)
        print(fw,'empty BASE')
        return
    s=run_test_in_sandbox(code,Path(mod['module_path']),Path(mod['target_python']),rerun_count=1,timeout_sec=120)
    assert s.verdict=='VALID_PASS'
    state['base_cov_pct']=s.valid_line_coverage_pct
    atomic_json(d/'state.json',state)
    class Seen(Exception):pass
    def capture(client,msgs):raise Seen(msgs)
    results={}
    for arm in ['off','on']:
        with patch.object(BudgetedLLMClient,'chat',capture),patch('return_probe.instrument',instrument):
            try:refine(mod,state,arm)
            except Seen as e:results[arm]=e.args[0]
    results['generic']=[dict(m) for m in results['off']]
    results['generic'][1]['content']+='\n'+GENERIC
    for arm in ('off','on'):results[arm][1]['content']+='\n'+suffix
    alerts=results['on']!=results['off']
    jobs={}
    for k,v in results.items():
        atomic_json(d/k/'messages.json',v)
        if k=='on' and not alerts:continue
        jobs[k]=dict(request=digest(v),mod=mod,initial=h['total_tokens'])
    atomic_json(d/'plan.json',dict(jobs=jobs,alert=alerts,state=sha(d/'state.json')))
    print(fw,'alert',alerts,flush=True)

def refine(mod,state,arm):
    opts=dict(mod,dev_one_attempt=True,dev_return_probe=True,dev_reuse_merge=True,dev_return_feedback=arm=='on')
    return run_p3_qsemcov(opts,state,BASE_URL,'','DeepSeek',p3_budget=1)

def generate(fw):
    d=root/fw
    spec=read(d/'plan.json')
    assert sha(d/'state.json')==spec['state']
    state=read(d/'state.json')
    mod=plan['jobs'][fw]['mod']
    codes={}
    for arm in ['generic','off','on']:
        key='off' if arm=='on' and not spec['alert'] else arm
        assert read(d/key/'messages.json')==read(d/arm/'messages.json')
        extra=GENERIC if arm=='generic' else suffix
        with patch.object(BudgetedLLMClient,'chat',chat_from(d/key,extra)),patch('return_probe.instrument',instrument):
            code,h=refine(mod,state,arm)
        h.update(actual_request=spec['jobs'][key]['request'],response_from=key,offline_replay=True)
        assert h['total_tokens']==read(d/key/'response.json')['audit']['used']
        atomic_json(d/arm/'generation.json',h)
        atomic_text(d/arm/'single.py',code)
        codes[arm]=code
    if not spec['alert']:assert codes['off']==codes['on']
    for arm,code in codes.items():
        if arm=='generic':final=code
        elif '# === Segment 1 ===' not in codes['generic']:final=code
        else:final=combine(codes['generic'],code,1)
        atomic_text(d/arm/'suite.py',final)
    print(fw,'merged',flush=True)

def grade(fw):
    from quantum_mutator import MutantSpec
    from exp2_grading import grade_test_suite
    d=root/fw
    assert sha(d/'pool.json')==plan['pools'][fw]
    pool=[MutantSpec(**x) for x in read(d/'pool.json')]
    mod=dict(plan['jobs'][fw]['mod'],frozen_mutants_total=len(pool),frozen_mutants_quantum=sum(x.family=='QUANTUM' for x in pool),
             frozen_mutants_classical=sum(x.family=='CLASSICAL' for x in pool))
    cached={}
    for arm in ['generic','off','on']:
        dest=d/arm
        sig=sha(dest/'suite.py')
        if sig not in cached:
            g=grade_test_suite((dest/'suite.py').read_text(encoding='utf8'),mod,pool)
            cached[sig]=(arm,json.loads(json.dumps(g,default=list)))
        source,g=cached[sig]
        atomic_json(dest/'score.json',dict(g,scored_from=source))
        print(fw,arm,source,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='freeze':
        root=ROOT/time.strftime('frozen_pair_%Y%m%d_%H%M%S')
        root.mkdir()
        freeze(root)
    else:
        root=ROOT/sys.argv[2]
        assert root.resolve().parent==ROOT.resolve() and root.name.startswith('frozen_pair_')
        plan=read(root/'plan.json')
        assert all(sha(f)==h for f,h in plan['files'].items())
        assert all(sha(j['mod']['module_path'])==j['source'] for j in plan['jobs'].values())
        if action in ('base','requests'):
            jobs=[(root,k) for k in targets] if action=='base' else [(root/fw,k) for fw in targets if (root/fw/'plan.json').exists() for k in read(root/fw/'plan.json')['jobs']]
            assert len(jobs)<=6 and all(not (d/k/'started').exists() for d,k in jobs)
            with ThreadPoolExecutor(2) as pool:list(pool.map(lambda x:send(*x),jobs))
        elif action=='score':
            with ThreadPoolExecutor(2) as pool:list(pool.map(grade,[fw for fw in targets if (root/fw/'plan.json').exists()]))
        else:
            for fw in sys.argv[3:] or targets:
                assert fw in targets
                if action=='setup':setup(fw)
                elif action=='generate' and (root/fw/'plan.json').exists():generate(fw)
