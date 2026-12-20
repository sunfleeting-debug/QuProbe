"""Verify the local method snapshot and previously pinned target containers. Never run generation."""
import json,hashlib,sys,csv
from pathlib import Path
d=Path(__file__).resolve().parent
root=d.parent
bench=root/'QuProbe/quantum_testgen_bench'
def get(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,reason):
    if not ok:raise ValueError(reason)
ref=root/'fair_preflight_20261218_143659'
test=root/'fair_preflight_20261220_202555'
pins=get(ref/'candidate/local_image_ids.json')
env=get(test/'environment.json')
check(len(env)==12 and sorted(x['image'] for x in env if x['image'])==sorted(pins.values()),'image mismatch')
check(get(ref/'environment.json')==env,'environment drift')
for k,v in get(ref/'candidate_hashes.json').items():check(sha(ref/k)==v,k)
for k,v in get(test/'inputs.json').items():check(sha(root/k)==v,k)
rows=list(csv.DictReader((test/'matrix.csv').open(encoding='utf-8-sig')))
check(len(rows)==60 and all(row['env_ok']==row['source_ok']=='True' for row in rows),'matrix')
mods=get(ref/'candidate/exp2_manifest.json')['quantum_modules']
check(len(mods)==20,'missing module')
for m in mods:
    check(m['dev_token_limit']==400000 and m['dev_estimator']=='dsv4_chat_margin_v3',m['module_import'])
    check(not any(k.startswith('dev_') and k not in ['dev_token_limit','dev_estimator'] for k in m),'experimental option')
    check(m['docker_image'] in pins and m['swe_docker_image'] in pins,'missing tag')
    text=Path(m['module_path']).read_text(encoding='utf8')
    check(all(x['modules'][m['module_import']]['sha']==hashlib.sha256(text.encode()).hexdigest() for x in env if x['framework']==m['framework']),'target drift')
paths=[bench/k for k in ['run_exp2_eval.py','run_phase3_baselines.py','sandbox_runner.py','qsemcov.py','equiv_fp_eval.py','quantum_mutator.py','exp2_grading.py','exp2_run_store.py','agent_relay.py','token_guard.py','fair_archive.py','fair_task.py','fair_deadline.py','fair_preflight.py','fair_harness.py','fair_dev400.py','phase_focus.py','action_focus.py']]
paths.extend([test/'matrix.csv',test/'environment.json',test/'inputs.json',ref/'candidate_hashes.json',root/'QuProbe/docs/EXP2_FAIRNESS_2026-12-18.md',Path(__file__).resolve()])
record=dict(scope='Candidate only; archived 20 modules are for follow-up comparisons, not independent generalization.',arms=sorted(set(x['method'] for x in rows)),full=dict(base_max_calls=8,p3_max_calls=4,qsemcov=True,eqgate=True,experimental_flags=[]),token_cap=400000,seconds=1800,hashes={str(p.relative_to(root)):sha(p) for p in paths})
path=d/'candidate_lock.json'
if sys.argv[1:]==['--create']:
    with path.open('x',encoding='utf8') as f:json.dump(record,f,indent=2)
check(get(path)==record,'candidate lock mismatch')
print('Verified',len(paths),'files,',len(pins),'images,',len(mods),'modules and',len(rows),'planned jobs')
