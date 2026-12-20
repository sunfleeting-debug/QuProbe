"""Read-only, fixed-denominator summary of 400k pilot records."""
from run_dev_paired import ROOT,read,Path,sys,json
import hashlib,csv
out=ROOT/'dev400_audit_20261217'
out.mkdir(exist_ok=True)
rows=[]
hashes={}
for name in sys.argv[1:]:
    d=ROOT/name
    m,=read(d/'exp2_manifest.json')['quantum_modules']
    n=m['module_import']
    assert m['dev_token_limit']==400000 and m['dev_estimator']=='dsv4_chat_margin_v3'
    pool=read(d/'exp2_frozen_mutants.json')[n]
    for method in ['BASE','QSemCov_Full','B5_swe_agent','B6_deepseek_harness']:
        source=d
        if m['framework']=='qiskit' and method=='B5_swe_agent':
            source=ROOT/'exp2_dev400_b5retry_20261217_142524'
            assert read(source/'exp2_manifest.json')==read(d/'exp2_manifest.json')
            assert read(source/'exp2_frozen_mutants.json')==read(d/'exp2_frozen_mutants.json')
        p=source/'runs_deepseek'/method
        f=p/(n+'.json')
        if not f.exists():
            print('missing',n,method)
            continue
        g=read(f)
        h=g['gen_meta']
        a=h['budget_audit']
        sb=g['sandbox']
        mut=g['passing_only_mutation']
        assert a['used']==h['total_tokens']==a['observed_total']<=400000
        assert a['estimator']==m['dev_estimator'] and not h.get('leakage_detected')
        assert mut['total_fixed_mutants']==len(pool)
        if method.startswith(('B5','B6')):
            j=read(p/(n+'.relay.json'))
            assert j['observed_total']==a['used'] and not j['violations']
        for path in [f,p/(n+'.py'),source/'exp2_frozen_mutants.json',source/'exp2_manifest.json',source/'runs_deepseek/PRE_RUN_FREEZE_SHA256.json']:
            hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(dict(framework=m['framework'],method=method,verdict=sb['verdict'],tokens=a['used'],calls=h['api_calls'],wall=h['gen_wall_sec'],stopped=a['stopped'],passed=g['testcase_stats']['passed'],tests=g['testcase_stats']['total'],LC=g['passing_only_sandbox']['valid_line_coverage_pct'],BC=g['passing_only_sandbox']['valid_branch_coverage_pct'],detected=mut['killed_total'],total=len(pool),quantum=mut['quantum_killed'],qt=mut['quantum_fixed_mutants'],timeouts=mut['killed_timeout_count'],source=name))
        rows[-1]['source']=source.name
        print(*list(rows[-1].values())[:-1])
if len(rows)==16 and len({x['framework'] for x in rows})==4:
    with (out/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'hashes.json').write_text(json.dumps(hashes,indent=2))
    for method in dict.fromkeys(x['method'] for x in rows):
        rr=[x for x in rows if x['method']==method]
        print(method,sum(x['verdict']=='VALID_PASS' for x in rr),{k:sum(x[k] for x in rr) for k in ['tokens','wall','detected','total','quantum','qt','timeouts','LC','BC']})
