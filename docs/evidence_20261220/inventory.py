"""Offline candidate inventory. Does not generate tests or inspect their outcomes."""
from pathlib import Path
import sys,hashlib,json,csv,re,collections
d=Path(__file__).resolve().parent
root=d.parents[2]
bench=root/'QuProbe/quantum_testgen_bench'
sys.path.insert(0,str(bench))
import build_exp2_unseen20_v2 as b
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
hist=read(bench/'exp2_unseen20_v2/exp2_manifest.json')
ex,counts=b.load_strict_exclusions()
seen={m['module_import'] for m in hist['quantum_modules']}
for f in root.glob('*/exp2_manifest.json'):
    seen.update(m['module_import'] for m in read(f).get('quantum_modules',[]))
pattern=re.compile(r'\b(?:cirq|qutip|pennylane|qiskit)(?:\.[A-Za-z_]\w*)+')
for f in [*bench.glob('*.py'),*root.glob('*/report.md'),*root.glob('*/plan.json')]:
    seen.update(pattern.findall(f.read_text(encoding='utf8',errors='replace')))
for f in root.glob('*/*/*.generated.json'):
    seen.add(f.name[:-len('.generated.json')])
seen.update(r['module_import'] for r in csv.DictReader((bench/'track_m_quantum_modules_60.csv').open(encoding='utf-8-sig')))
print(counts,flush=True)
rows=[]
for fw in b.FW_HARD_SUBDIRS:
    pkg=b.get_pkg_root(fw)
    files=set()
    for sub in b.FW_HARD_SUBDIRS[fw]:
        sp=pkg/sub
        files.update([sp] if sp.is_file() else sp.rglob('*.py'))
    for fp in sorted(files):
        rel=fp.relative_to(pkg)
        if any(part.startswith('_') or any(x in part.lower() for x in b.EXCLUDE_NAME_PARTS) for part in rel.parts):continue
        n=fw+'.'+'.'.join(rel.with_suffix('').parts)
        r=dict(framework=fw,module=n,sha256=digest(fp),reason='',loc='',branches='',q_available='',total_available='')
        rows.append(r)
        if n in ex or n in seen:
            r['reason']='historical_or_mentioned'
            continue
        try:
            st=b.get_target_module_structure(fp)
            r['loc']=st['num_executable_lines']
            r['branches']=st['num_branch_headers']
            if not (80<=r['loc']<=720 and 15<=r['branches']<=160):
                r['reason']='size';continue
            ms,_=b._filter_safe_mutants(fp)
            r['q_available']=sum(m.family=='QUANTUM' for m in ms)
            r['total_available']=len(ms)
            r['reason']='candidate_only' if r['q_available']>=2 and len(ms)>=20 else 'pool'
        except Exception as e:r['reason']=type(e).__name__
    print(fw,collections.Counter(r['reason'] for r in rows if r['framework']==fw),flush=True)
with (d/'inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
