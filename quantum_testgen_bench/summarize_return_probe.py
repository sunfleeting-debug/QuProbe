from dev_observation import *
from collections import Counter
root=ROOT/sys.argv[1]
rows=[]
apis=[]
for f in folders:
 m,=read(f/'exp2_manifest.json')['quantum_modules']
 for arm in ['BASE','QSemCov_Full','B6_deepseek_harness']:
    fw=m['framework']
    d=root/fw/arm
    before=read(d/'original.json')
    after=read(d/'replay.json')
    assert before['passed']==after['passed'] and not after['failed'] and before['obligations']==after['obligations']
    calls=after['return_probe']
    assert calls
    c=Counter(r['status'] for r in calls)
    rows.append([fw,arm,after['passed'],after['qsemcov_pct'],len(calls),c['direct'],c['indirect'],c['unobserved']])
    for api in sorted({r['api'] for r in calls}):
        items=[r for r in calls if r['api']==api]
        count=Counter(r['status'] for r in items)
        apis.append([fw,arm,api,len(items),count['direct'],count['indirect'],count['unobserved'],sorted({r['line'] for r in items if r['status']!='direct'})])
        if not count['direct']: print(fw,arm,api,len(items))
print('Totals',[sum(r[i] for r in rows) for i in [2,4,5,6,7]])
for name,fields,data in [('summary','framework,method,passed,sem_pct,calls,direct,indirect,unobserved',rows),('apis','framework,method,api,calls,direct,indirect,unobserved,review_lines',apis)]:
    with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(fields.split(',')); w.writerows(data)
