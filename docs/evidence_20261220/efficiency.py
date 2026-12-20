from pathlib import Path
import json,csv
d=Path(__file__).resolve().parent
p=d.parents[1]/'quantum_testgen_bench/exp2_unseen20_v2'
def read(x):return json.loads(x.read_text(encoding='utf8'))
summary=read(p/'UNSEEN20_15ARM_MASTER_SUMMARY.json')['arms_15']
fair={(r['method'],r['module_import']):r for r in read(p/'sota_eval/SOTA_FULL20_FAIR_AUDIT.json')['graded_records']}
rows=[]
for a,r in summary.items():
    counts=[]
    for m in read(p/'exp2_manifest.json')['quantum_modules']:
        n=m['module_import']
        paths=[p/x/a/(n+'.json') for x in ['runs_deepseek','ablation_pure_feedback','agent_eval/runs_deepseek','sota_eval/runs_deepseek']]
        found=[x for x in paths if x.exists()]
        if found:
            assert len(found)==1
            b=read(found[0])
        elif (a,n) in fair:b=fair[a,n]
        else:
            assert (a,n)==('B8_codex_cli','cirq.experiments.xeb_fitting')
            b=read(p/'agent_eval/B8_XEB_CLEAN_GRADE.json')
        counts.append(b['gen_meta']['total_tokens'])
    t=sum(counts)
    assert len(counts)==20 and round(t/20000,1)==r['avg_tokens_k']
    rows.append(dict(method=a,total_tokens=t,qtm=r['qtm_killed'],per100k=f"{100000*r['qtm_killed']/t:.2f}"))
    print(rows[-1])
with (d/'efficiency.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,list(rows[0])); w.writeheader(); w.writerows(rows)
