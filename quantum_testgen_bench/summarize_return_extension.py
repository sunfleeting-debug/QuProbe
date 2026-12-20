from dev_return_extension import ROOT,OLD,GENERIC,read,digest,sha,atomic_json,sys
import csv
from pathlib import Path
root=ROOT/sys.argv[1]
tri=root/'posthoc_indexed/triad'
def write(name,rows):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
rows=[]
pairs=[]
fingerprints=set()
for label,dirs in [('pennylane.math.fidelity',[OLD/'off',root/'generic',OLD/'on']),
                   ('qutip.solver.countstat',[tri/a for a in ['off','generic','on']])]:
    messages=[read(d/'messages.json') for d in dirs]
    a,b,c=messages
    assert a[0]==b[0]==c[0] and b[1]['content']==a[1]['content']+'\n'+GENERIC
    assert GENERIC in c[1]['content'][len(a[1]['content']):] and c[1]['content'].startswith(a[1]['content']+'\n')
    results={}
    for d,msg in zip(dirs,messages):
        response=read(d/'response.json')
        assert response['request']==digest(msg)
        s=response['stats']
        fingerprints.add(tuple(s['system_fingerprints']))
        h=read(d/'generation.json')
        g=read(d/'score.json')
        m=g['mutation']
        sb=g['sandbox']
        assert s['calls_used']==1 and s['seed']==42 and s['temperature']==0 and h['enable_equiv_gate']
        assert sb['verdict']=='VALID_PASS' and sb['passed_runs']==3 and not sb['flaky']
        assert h['total_tokens']==response['audit']['used'] and response['audit']['events'][0]['cap']==16384
        rows.append(dict(module=label,arm=d.name,tests=g['testcase_stats']['passed'],q=m['quantum_killed'],
            q_total=m['quantum_fixed_mutants'],detected=m['killed_total'],total=m['total_fixed_mutants'],
            line=sb['valid_line_coverage_pct'],branch=sb['valid_branch_coverage_pct'],sem=h['qsemcov_final_pct'],
            remaining=bool(h['remaining']),added=s['total_tokens'],with_base=h['total_tokens'],truncated=s['length_truncations'],
            gate=h['round_logs'][0]['equiv_gate_status'],base=h['base_hash']))
        results[d.name]={x['mutant_id']:x['killed'] for x in m['details']}
    assert len({x['base'] for x in rows[-3:]})==1
    assert results['off'].keys()==results['generic'].keys()==results['on'].keys()
    for mid in results['off']:
        pairs.append(dict(module=label,mutant=mid,**{k:r[mid] for k,r in results.items()}))
write('summary.csv',rows)
write('paired.csv',pairs)
ledger=[]
for p in sorted(root.rglob('response.json')):
    r=read(p)
    u=read(p.with_name('usage.json'))
    assert len(u['events'])==1 and not u['violations'] and u['events'][0]['cap']==16384
    assert u['total']==r['audit']['used'] and digest(read(p.with_name('messages.json')))==r['request']
    fingerprints.add(tuple(r['stats']['system_fingerprints']))
    ledger.append(dict(job=str(p.parent.relative_to(root)),**{k:r['stats'][k] for k in ['prompt_tokens','completion_tokens','total_tokens','length_truncations']}))
write('usage.csv',ledger)
assert len(ledger)==8 and len(fingerprints)==1
print('New tokens',sum(x['total_tokens'] for x in ledger))
screens=[]
for k,v in read(root/'posthoc_indexed/screen.json').items():
    d=root/k
    s=read(d/'screen.json')
    old=read(d/'screen_seeded.json') if k=='cirq' else s
    screens.append(dict(module=v['module'],first_status=s['status'],tests=old['tests'],calls=old['calls'],
          comparison=old['contexts']['comparison'],unknown=old['contexts'].get('unknown',0),original_alert=old['eligible'],
          indexed_alert=v['eligible']))
write('screen.csv',screens)
paths=[p for p in root.rglob('*') if p.is_file() and p.suffix!='.pyc' and p.name!='checksums.json']
paths.extend(Path(f).resolve() for f in [__file__,'dev_return_extension.py','audit_return_extension.py','generic_weight_check.py',
    'indexed_return_probe.py','dev_indexed_screen.py','dev_indexed_pair.py'])
atomic_json(root/'checksums.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
