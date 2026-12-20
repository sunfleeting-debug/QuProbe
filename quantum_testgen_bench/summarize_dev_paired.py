import csv,json,sys,hashlib
from pathlib import Path
root=Path(sys.argv[1])
def read(p):return json.loads(p.read_text(encoding='utf8'))
rows=[]
for p in sorted(root.glob('*/*/score.json')):
    a=p.parent
    b=a if a.name!='gated' else a.parent/'enhanced'
    u=read(b/'usage.json')
    g=read(b/'generation.json')
    data=read(p)
    sb=data['grade']['sandbox']
    mut=data['grade']['passing_only_mutation']
    eq=data['eq']
    assert data['sha256']==hashlib.sha256((a/'suite.py').read_text(encoding='utf8').encode()).hexdigest()
    rows.append(dict(module=a.parent.name,arm=a.name,valid=sb['verdict'],LC=sb['valid_line_coverage_pct'],BC=sb['valid_branch_coverage_pct'],
        killed=mut['killed_total'],total=mut['total_fixed_mutants'],Q=mut['quantum_killed'],Qtotal=mut['quantum_fixed_mutants'],
        fp=eq.get('total_false_positives'),triggers=eq.get('total_triggered_checks'),incomplete=eq.get('incomplete'),
        cost=u['observed'],new=0 if a.name=='gated' else u['observed']-u['initial'],errors=g['llm_error_count'],
        budget_ok=not u['violations'] and u['observed']==u['charged']==g['total_tokens']<=200000,
        enhanced_steps=sum(bool(x.get('saturated_oracle')) for x in g['qsemcov_logs']),
        gate=read(a/'gate.json')['status'] if a.name=='gated' else '',sha256=data['sha256']))
if rows:
    with (root/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows: print(*list(row.values())[:-1])
    print('new',sum(r['new'] for r in rows))
