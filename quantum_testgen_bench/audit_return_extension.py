"""Offline replication of phase telemetry and the generic raw case."""
import sys,subprocess,json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dev_return_extension import ROOT,read,atomic_json,atomic_text,Path,run_qsemcov,build_feedback,groups,MOD,sha
from run_phase3_baselines import extract_python_code

root=ROOT/sys.argv[1]
plan=read(root/'plan.json')
def check_seed():
    d=root/'cirq'
    a,b=read(d/'observations.json')
    diffs=[(x,y) for x,y in zip(a['obligations'],b['obligations']) if x!=y]
    assert len(diffs)==1 and {k for k in diffs[0][0] if diffs[0][0][k]!=diffs[0][1][k]}=={'max_imag'}
    mod=plan['jobs']['cirq']['mod']
    code=(d/'suite.py').read_text(encoding='utf8')
    code=code.replace('import numpy as np\n','import numpy as np\nnp.random.seed(42)\n',1)
    atomic_text(d/'seeded.py',code)
    args=(code,mod['module_import'],Path(mod['module_path']),Path(mod['target_python']),180)
    pair=[run_qsemcov(*args,return_probe=enabled) for enabled in (False,True)]
    atomic_json(d/'seeded.json',json.loads(json.dumps(pair,default=list)))
    x,y=pair
    assert x['passed']==y['passed']==a['passed']==b['passed'] and x['obligations']==y['obligations']
    rows=y['return_probe']
    note=build_feedback(rows)
    out=dict(module=mod['module_import'],status='seeded',original_difference=diffs,tests=y['passed'],calls=len(rows),
        charged=read(d/'response.json')['stats']['total_tokens'],contexts=dict(Counter(groups(rows).values())),hint=note,eligible=bool(note))
    atomic_json(d/'screen_seeded.json',out)
    print(out,flush=True)
def check_case():
    d=root/'generic'
    code=extract_python_code(read(d/'response.json')['text'])
    path=d/'test_raw.py'
    atomic_text(path,code)
    r=subprocess.run([MOD['target_python'],'-m','pytest','-q','--tb=short','-p','no:cacheprovider',str(path),'-k','test_qsc_r1_vjp_batched_shapes'],capture_output=True,encoding='utf8',errors='replace',timeout=150)
    atomic_text(d/'raw_trace.txt',r.stdout+r.stderr)
    print(r.stdout[-980:],flush=True)
with ThreadPoolExecutor(2) as pool:
    futures=[pool.submit(f) for f in [check_seed,check_case]]
    for f in futures:f.result()
