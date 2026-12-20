from dev_context_eval import *
from collections import Counter
from return_probe import evidence
# Labels fixed from the upstream source, before examining probe output.
sources={
 'cirq':(pl,'cirq.qis.noise_utils','cirq/qis/noise_utils_test.py',[36,45,54,63,75,83,91],[]),
 'qutip':(repo/'.venv-qutip','qutip.core.expect','qutip/tests/core/test_expect.py',[89,94,101,108,128,145],[166,168,173,175])}
out=ROOT/time.strftime('flow_eval_%Y%m%d_%H%M%S')
out.mkdir()
print(out,flush=True)
manifest={}
for fw,(py,mod,path,values,types) in sources.items():
 file=py/'Lib/site-packages'/path
 manifest[fw]=dict(numeric=values,type_contract=types,sha=hashlib.sha256(file.read_bytes()).hexdigest())
manifest['files']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [__file__,'return_probe.py','qsemcov.py','dev_context_eval.py']}
(out/'labels.json').write_text(json.dumps(manifest,indent=2))
rows=[]
for fw,(py,mod,path,values,types) in sources.items():
 lib=py/'Lib/site-packages'
 args=((lib/path).read_text(encoding='utf8'),mod,lib/(mod.replace('.','/')+'.py'),py/'Scripts/python.exe',180)
 a=run_qsemcov(*args)
 b=run_qsemcov(*args,return_probe=True)
 (out/(fw+'.json')).write_text(json.dumps([a,b],default=list))
 print(fw,a.get('passed'),b.get('passed'),a.get('error'),b.get('error'),flush=True)
 assert a.get('passed') and a['passed']==b['passed'] and not (a['failed'] or b['failed']) and a['obligations']==b['obligations']
 for line in values+types:
    rs=[r for r in b['return_probe'] if r['line']==line]
    rows.append(dict(framework=fw,line=line,label='numeric' if line in values else 'type_contract',
                     calls=len(rs),result=verdict(rs) if rs else 'untracked',
                     evidence=json.dumps(Counter(map(evidence,rs)),sort_keys=True)))
    print(rows[-1])
with (out/'sites.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]))
 w.writeheader()
 w.writerows(rows)
