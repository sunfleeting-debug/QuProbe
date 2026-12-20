"""Read sealed historical runs, never issue model requests or alter source data."""
import json, csv
from pathlib import Path
from collections import Counter
out=Path(__file__).resolve().parent
root=out.parents[1]/"quantum_testgen_bench/exp2_unseen20_v2"
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def scores(p):
    return {x["mutant_id"]:x for x in p["passing_only_mutation_details"] if x["family"]=="QUANTUM"}
full=root/"runs_deepseek/QSemCov_Full"
ctrl=root/"ablation_pure_feedback/QSemCov_NoObs_SameBudget"
nogate=root/"runs_deepseek/QSemCov_no_EqGate"
rows=[]
disagreements=[]
for gen in sorted(full.glob("*.generated.json")):
    n=gen.name[:-len(".generated.json")]
    f,c,g=[read(d/(n+".json")) for d in [full,ctrl,nogate]]
    a,b=scores(f),scores(c)
    assert a.keys()==b.keys()
    fx,gx=f['p3_equiv_fp'],g['p3_equiv_fp']
    row=dict(module=n,full_tokens=read(gen)["gen_meta"]["total_tokens"],QTM=len(a),full_hits=sum(t['killed'] for t in a.values()),noobs_hits=sum(t['killed'] for t in b.values()),full_only=0,noobs_only=0,full_fp=fx['p3_total_fp'],full_checks=fx['p3_total_triggered'],nogate_fp=gx['p3_total_fp'],nogate_checks=gx['p3_total_triggered'])
    for k,x in a.items():
        y=b[k]
        assert (x['operator'],x['lineno'])==(y['operator'],y['lineno'])
        if x['killed']==y['killed']:continue
        direction='full_only' if x['killed'] else 'noobs_only'
        row[direction]+=1
        disagreements.append(dict(module=n,mutant=k,operator=x['operator'],line=x['lineno'],direction=direction,failed_tests=json.dumps((x if x['killed'] else y)['failed_tests']),full_line=x['is_line_covered'],noobs_line=y['is_line_covered'],full_status=x['status'],noobs_status=y['status']))
    rows.append(row)
assert len(rows)==20
totals={k:sum(r[k] for r in rows) for k in rows[0] if k!='module'}
print(totals)
print('QTM per 100k tokens:',100000*totals['full_hits']/totals['full_tokens'])
print('W/T/L', Counter((r['full_hits']>r['noobs_hits'])-(r['full_hits']<r['noobs_hits']) for r in rows))
print('Disagreements',Counter((r['direction'],r['full_line'],r['noobs_line']) for r in disagreements))
print('Operator',Counter((r['direction'],r['operator']) for r in disagreements))
print('Module',Counter((r['direction'],r['module']) for r in disagreements))
print('EqGate',[(r['module'],r['full_fp'],r['full_checks'],r['nogate_fp'],r['nogate_checks']) for r in rows if r['full_checks'] or r['nogate_checks']])
for name,data in [('module_audit',rows),('qtm_changes',disagreements)]:
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,list(data[0]))
        w.writeheader()
        w.writerows(data)
groups=Counter()
for r in rows:
    fn=r['module']+'.json'
    a,b=scores(read(full/fn)),scores(read(ctrl/fn))
    for k,x in a.items():
        y=b[k]
        groups[(x['is_line_covered'],y['is_line_covered'],x['killed'],y['killed'])]+=1
print('Full and NoObs line coverage, then detections:',groups)
print('By status:',Counter((r['full_status'],r['noobs_status']) for r in disagreements))

