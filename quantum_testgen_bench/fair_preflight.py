"""Offline manifest and environment audit. No generation, grading or API access."""
import csv,hashlib,json,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
probe="""import importlib,importlib.util,json,sys,hashlib
from pathlib import Path
for name in sys.argv[1:]:
 try:
  module=importlib.import_module(name)
  data=Path(module.__file__).read_text(encoding='utf8').encode()
  info=dict(sha=hashlib.sha256(data).hexdigest(),backends=[b for b in ['jax','torch','tensorflow','autograd','matplotlib'] if importlib.util.find_spec(b)],version=str(getattr(importlib.import_module(name.split('.')[0]),'__version__',None)))
 except Exception as exc:info=dict(error=type(exc).__name__)
 print('AUDIT '+json.dumps([name,info]))
"""
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(task):
    fw,tag,mods=task
    names=[m['module_import'] for m in mods]
    image=None
    if tag=='local':cmd=[mods[0]['target_python']]
    else:
        ref='quprobe-local/'+dict(cirq='cirq-ag',qutip='qutip-plot',pennylane='pennylane-plot').get(fw,fw)+':'+tag
        image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',ref],timeout=30,text=True).strip()
        cmd=['docker','run','--rm','--network','none','--entrypoint','python',image]
    p=subprocess.run(cmd+['-c',probe,*names],timeout=180,capture_output=True)
    results=dict(json.loads(line[6:]) for line in p.stdout.splitlines() if line.startswith(b'AUDIT '))
    assert set(results)==set(names) and not p.returncode,(fw,tag,p.returncode)
    print(fw,tag,len(results),flush=True)
    return dict(framework=fw,tag=tag,image=image,modules=results)

def main():
    root=ROOT/time.strftime('fair_preflight_%Y%m%d_%H%M%S')
    root.mkdir()
    print(root,flush=True)
    a,b=[ROOT/k for k in ('exp2_local_inputs','exp2_agent_inputs')]
    files=[d/n for d in (a,b) for n in ('exp2_manifest.json','exp2_frozen_mutants.json')]
    mods=read(files[0])['quantum_modules']
    pool=read(files[1])
    assert pool==read(files[3])
    others={m['module_import']:m for m in read(files[2])['quantum_modules']}
    assert len(mods)==len(pool)==20 and Counter(m['framework'] for m in mods)==dict.fromkeys(['qiskit','qutip','cirq','pennylane'],5)
    for m in mods:
        name=m['module_import']
        assert m['module_path']==others[name]['module_path']
        assert len(pool[name])==len({x['mutant_id'] for x in pool[name]})==20
        assert sum(x['family']=='QUANTUM' for x in pool[name])==m['frozen_mutants_quantum']
    assert sum(m['frozen_mutants_quantum'] for m in mods)==114
    tasks=[(fw,t,[m for m in mods if m['framework']==fw]) for fw in sorted({m['framework'] for m in mods}) for t in ('local','agents','swe')]
    with ThreadPoolExecutor(3) as workers:results=list(workers.map(check,tasks))
    (root/'environment.json').write_text(json.dumps(results,indent=2))
    matrix=[]
    for m in mods:
        name=m['module_import']
        info=[r['modules'][name] for r in results if name in r['modules']]
        expected=hashlib.sha256(Path(m['module_path']).read_text(encoding='utf8').encode()).hexdigest()
        match=len(info)==3 and all(x.get('sha')==expected for x in info)
        aligned=match and all(x==info[0] for x in info)
        for method in ('QSemCov_Full','B6_deepseek_harness','B5_swe_agent'):
            matrix.append(dict(module=name,framework=m['framework'],method=method,quantum=m['frozen_mutants_quantum'],
                total=20,token_cap=400000,seconds=1800,source_ok=match,env_ok=aligned))
    with (root/'matrix.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(matrix[0]));w.writeheader();w.writerows(matrix)
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files+[Path(__file__).resolve()]}
    (root/'inputs.json').write_text(json.dumps(hashes,indent=2))
    print(Counter((x['source_ok'],x['env_ok']) for x in matrix[::3]))
if __name__=='__main__':main()
