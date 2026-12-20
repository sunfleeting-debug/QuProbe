from dev_context_eval import *
from collections import Counter,defaultdict
out=ROOT/sys.argv[1]
rows=[]
for d in sorted(out.glob('*/*/after.json')):
    b=json.loads(d.read_text())
    a=json.loads(d.with_name('before.json').read_text())
    assert a['passed']==b['passed'] and not a['failed'] and not b['failed'] and a['obligations']==b['obligations']
    print(d.parent.parent.name,d.parent.name,a['passed'],a['obligations']==b['obligations'])
    fw=d.parent.parent.name
    groups=defaultdict(list)
    if d.parent.name=='examples':
        for record in b['return_probe']:groups[record['line']].append(record)
        for x in json.loads(d.with_name('labels.json').read_text()):
            rows.append(dict(framework=fw,**x,result=verdict(groups[x['line']])))
    else:
        for r in b['return_probe']:
            groups[r['api'],','.join(x for x in r['inputs'] if not x.endswith('unknown')) or 'unknown'].append(r)
        result=[dict(api=k[0],inputs=k[1],calls=len(v),lines=sorted(set(r['line'] for r in v)),result=verdict(v)) for k,v in groups.items()]
        print(len(b['return_probe']),Counter(r['result'] for r in result),[r for r in result if r['result']=='flag'])
        d.with_name('contexts.json').write_text(json.dumps(result,indent=2))
with (out/'examples.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(Counter((x['label'],x['result']) for x in rows))
print(Counter(x['check'] for x in rows if x['label']=='weak' and x['result']!='flag'))
