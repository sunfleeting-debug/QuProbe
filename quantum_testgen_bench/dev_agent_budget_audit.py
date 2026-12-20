"""Offline comparison of QuTiP pilots. Preserve uptake failures and distinguish versions."""
from run_dev_paired import ROOT,read
import csv,sys,hashlib
new=ROOT/sys.argv[1]
old=ROOT/'exp2_dev_agents200_20261217_092914'
retry=ROOT/'exp2_dev_agents200_v3_20261217_094223'
pool='exp2_frozen_mutants.json'
assert len({hashlib.sha256((p/pool).read_bytes()).hexdigest() for p in (old,retry,new)})==1
rows=[]
for limit in [200000,400000]:
    for arm in ['QSemCov_Full','B5_swe_agent','B6_deepseek_harness']:
        root=new if limit==400000 else retry if arm.startswith('B6') else old
        d=root/'runs_deepseek'/arm
        path=d/'qutip.entropy.json'
        if not path.exists():
            print('missing',arm)
            continue
        g=read(path)
        meta=g['gen_meta']
        audit=meta['budget_audit']
        assert audit['limit']==limit and audit['used']==audit['observed_total']==meta['total_tokens']<=limit
        assert not meta.get('leakage_detected')
        sb=g['sandbox']
        m=g['passing_only_mutation']
        assert m['total_fixed_mutants']==10 and m['quantum_fixed_mutants']==5
        if arm.startswith('B'):
            j=read(d/'qutip.entropy.relay.json')
            assert not j['violations'] and j['observed_total']==audit['used']
        row=dict(limit=limit,method=arm,estimator=audit['estimator'],calls=meta['api_calls'],tokens=audit['used'],
                 wall=meta['gen_wall_sec'],stopped=audit['stopped'],verdict=sb['verdict'],
                 passed=g['testcase_stats']['passed'],total=g['testcase_stats']['total'],
                 po_LC=g['passing_only_sandbox']['valid_line_coverage_pct'],po_BC=g['passing_only_sandbox']['valid_branch_coverage_pct'],
                 po_all=m['killed_total'],po_q=m['quantum_killed'],timeout_kills=m['killed_timeout_count'],source=root.name)
        print(*list(row.values())[:-1])
        rows.append(row)
if len(rows)==6:
    with (new/'budget_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
