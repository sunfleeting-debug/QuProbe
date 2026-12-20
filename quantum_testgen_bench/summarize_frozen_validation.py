from dev_frozen_pair import ROOT, read, sha, digest, sys, csv, atomic_json, targets
p=ROOT/sys.argv[1]
original=ROOT/p.name.removesuffix('_infra01')
rows=[]
for fw in targets:
    d=p/fw
    assert not read(d/'plan.json')['alert']
    assert sha(d/'on/messages.json')==sha(d/'off/messages.json')
    assert sha(d/'on/suite.py')==sha(d/'off/suite.py')
    previous=set()
    cost=0
    for stage in ['base','generic','off','on']:
        folder=d if stage=='base' else d/stage
        if stage!='on':
            response=read(folder/'response.json')
            assert digest(read(folder/'messages.json'))==response['request']
            assert not read(folder/'usage.json')['violations']
            cost+=response['stats']['total_tokens']
            assert cost<=400000 and response['stats']['calls_used']==1
        g=read(original/'base_audit'/(fw+'_score.json')) if stage=='base' else read(folder/'score.json')
        m=g['mutation']
        s=g['sandbox']
        current={v['mutant_id'] for v in m['details'] if v['killed']}
        assert len(current)==m['killed_total']
        rows.append(dict(module=fw,stage=stage,passed=g['testcase_stats']['passed'],verdict=s['verdict'],runs=s['passed_runs'],
            LC=s['valid_line_coverage_pct'],BC=s['valid_branch_coverage_pct'],q=m['quantum_killed'],nq=m['quantum_fixed_mutants'],
            total=len(current),pool=m['total_fixed_mutants'],cumulative=cost,new=sorted(current-previous),lost=sorted(previous-current),
            reuse=g.get('scored_from','base'),gate='' if stage=='base' else read(folder/'generation.json')['round_logs'][0]['equiv_gate_status']))
        previous=current
with (p/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
atomic_json(p/'checksums.json',{str(x.relative_to(ROOT)):sha(x) for r in (original,p) for x in r.rglob('*') if x.is_file() and x.name!='checksums.json'})
