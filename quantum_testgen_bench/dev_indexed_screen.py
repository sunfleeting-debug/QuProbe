"""Post-hoc diagnostic replication on all four development suites."""
from unittest.mock import patch
from dev_return_extension import ROOT,read,atomic_json,Path,run_qsemcov,build_feedback,groups,sha,Counter,sys,json,ThreadPoolExecutor
from indexed_return_probe import instrument
root=ROOT/sys.argv[1]
plan=read(root/'plan.json')
dest=root/'posthoc_indexed'
dest.mkdir()
keys=[k for k in plan['jobs'] if k!='generic']
atomic_json(dest/'plan.json',dict(modules=keys,indexed=sha('indexed_return_probe.py'),probe=sha('return_probe.py'),script=sha(__file__),
    rule='Post-hoc repeat of all four, keeping seed 42 for Cirq. Three paired requests per flagged module only. Seed 42, one per arm, generic text unchanged. Fixed development pool at most five per family, seed 2026.'))
def run(key):
    d=root/key
    file='seeded' if key=='cirq' else 'suite'
    code=(d/(file+'.py')).read_text(encoding='utf8')
    orig,prev=read(d/('seeded.json' if key=='cirq' else 'observations.json'))
    job=plan['jobs'][key]
    mod=job['mod']
    assert sha(mod['module_path'])==job['source']
    b=run_qsemcov(code,mod['module_import'],Path(mod['module_path']),Path(mod['target_python']),180,return_probe=True)
    atomic_json(dest/(key+'.json'),json.loads(json.dumps(b,default=list)))
    assert orig['passed']==prev['passed']==b['passed'] and orig['obligations']==prev['obligations']==b['obligations']
    rows=b['return_probe']
    assert len(rows)==len(prev['return_probe'])
    note=build_feedback(rows)
    out=dict(module=mod['module_import'],suite=sha(d/(file+'.py')),tests=b['passed'],calls=len(rows),
             contexts=dict(Counter(groups(rows).values())),hint=note,eligible=bool(note))
    print(key,out,flush=True)
    return out
with patch('return_probe.instrument',instrument),ThreadPoolExecutor(2) as pool:
    atomic_json(dest/'screen.json',dict(zip(keys,pool.map(run,keys))))
