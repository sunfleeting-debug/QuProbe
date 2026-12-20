from dev_observation import *
from collections import defaultdict,Counter
from return_probe import evidence,verdict
categories=['direct','all_indices','derived','partial','metadata','discarded','type_contract','indirect','unobserved']
root=ROOT/sys.argv[1]
table=[]
for d in sorted(root.glob('*/*/replay.json')):
    after=read(d)
    before=read(d.with_name('original.json'))
    assert after['passed']==before['passed'] and after['obligations']==before['obligations'] and not after['failed']
    groups=defaultdict(list)
    for r in after['return_probe']:
        sig=','.join(x for x in r['inputs'] if not x.endswith('unknown')) or 'unknown'
        groups[r['api'],sig].append(r)
    for (api,sig),rs in groups.items():
        kinds=Counter(map(evidence,rs))
        table.append(dict(framework=d.parents[1].name,method=d.parent.name,api=api,inputs=sig,calls=len(rs),
            **{k:kinds[k] for k in categories},result=verdict(rs),
            lines=sorted(set(x['line'] for x in rs))))
assert len(list(root.glob('*/*/replay.json')))==12
for x in table:
    x['other_context_compared']=any(y['framework']==x['framework'] and y['method']==x['method'] and y['api']==x['api'] and y['inputs']!=x['inputs'] and y['result']=='comparison' for y in table)
    if x['result']!='comparison':print(x)
with (root/'contexts.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
print(len(table),{k:sum(x[k] for x in table) for k in ['calls',*categories]})
print(Counter(x['result'] for x in table))
