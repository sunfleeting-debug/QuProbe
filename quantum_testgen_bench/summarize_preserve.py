from dev_preserve import *
p=ROOT/sys.argv[1]
plan=read(p/'plan.json')
rows=[]
pairs=[]
assert sha('dev_preserve.py')==plan['script']
assert all(sha(f)==h for f,h in plan['records'].items())
for mode in ['archived','fresh']:
    for key,job in plan['jobs'].items():
        fw,arm=key.split('_')
        generic,src,n=sources[fw]
        d=p/mode/key
        second=p/key if mode=='fresh' else src/arm
        r=read(second/'response.json')
        h=read(second/'generation.json')
        assert digest(read(second/'messages.json'))==r['request']
        if mode=='fresh':
            assert r['request']==job['request'] and r['audit']['used']==job['initial']+r['stats']['total_tokens']
        for resp in [r,read(generic/'response.json')]:
            assert resp['stats']['calls_used']==1 and resp['audit']['events'][0]['cap']==16384
            assert resp['stats']['seed']==42 and resp['stats']['temperature']==0
        g=read(d/'score.json')
        baseline=read(generic/'score.json')
        m=g['mutation']
        s=g['sandbox']
        assert s['passed_runs']==3 and not s['flaky'] and s['verdict']=='VALID_PASS'
        old={v['mutant_id']:v['killed'] for v in baseline['mutation']['details']}
        assert set(old)=={v['mutant_id'] for v in m['details']}
        lost=[]
        for v in m['details']:
            mid=v['mutant_id']
            if old[mid] and not v['killed']:lost.append(mid)
            pairs.append(dict(mode=mode,module=fw,arm=arm,id=mid,generic=old[mid],combined=v['killed'],evidence=v['failed_tests'][:1]))
        expected=baseline['testcase_stats']['passed']+h['candidate_fn_stats']['accepted_fns']
        rows.append(dict(mode=mode,module=fw,arm=arm,passed=g['testcase_stats']['passed'],generic_plus_functions=expected,
            q=m['quantum_killed'],classical=m['classical_killed'],total=m['killed_total'],pool=m['total_fixed_mutants'],
            LC=s['valid_line_coverage_pct'],BC=s['valid_branch_coverage_pct'],lost=lost,gate=h['round_logs'][0]['equiv_gate_status'],
            truncated=r['stats']['length_truncations'],second=r['stats']['total_tokens'],cost=job['initial']+r['stats']['total_tokens']))
for name,data in [('summary',rows),('paired',pairs)]:
    with (p/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
print('charged',sum(r['second'] for r in rows if r['mode']=='fresh'))
atomic_json(p/'checksums.json',{str(x.relative_to(ROOT)):sha(x) for x in [*p.rglob('*'),Path(__file__).resolve(),Path('dev_preserve.py').resolve()] if x.is_file() and x.name!='checksums.json'})
