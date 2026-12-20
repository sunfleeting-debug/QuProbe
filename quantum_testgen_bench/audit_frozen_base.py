"""Offline only. Read fixed BASE, never alter the generation checkpoint."""
from dev_frozen_pair import ROOT, read, sha, atomic_json, targets, sys, json, ThreadPoolExecutor
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec
from return_feedback import groups
from collections import Counter
from qsemcov import run_qsemcov
from indexed_return_probe import instrument
from pathlib import Path
from unittest.mock import patch

root=ROOT/sys.argv[1]
plan=read(root/'plan.json')
assert all(sha(f)==h for f,h in plan['files'].items())
out=root/'base_audit'
out.mkdir(exist_ok=True)
def audit(fw):
    d=root/fw
    spec=read(d/'plan.json')
    assert sha(d/'pool.json')==plan['pools'][fw] and sha(d/'state.json')==spec['state']
    assert (read(d/'on/messages.json')!=read(d/'off/messages.json'))==spec['alert']
    code=(d/'base.py').read_text(encoding='utf8')
    assert code==read(d/'state.json')['base_code']
    pool=[MutantSpec(**v) for v in read(d/'pool.json')]
    m=dict(plan['jobs'][fw]['mod'],frozen_mutants_total=len(pool),frozen_mutants_quantum=sum(x.family=='QUANTUM' for x in pool),
           frozen_mutants_classical=sum(x.family=='CLASSICAL' for x in pool))
    assert sha(m['module_path'])==plan['jobs'][fw]['source']
    b=run_qsemcov(code,m['module_import'],Path(m['module_path']),Path(m['target_python']),180,return_probe=True)
    atomic_json(out/(fw+'_probe.json'),json.loads(json.dumps(b,default=list)))
    g=grade_test_suite(code,m,pool)
    atomic_json(out/(fw+'_score.json'),json.loads(json.dumps(g,default=list)))
    s=g['sandbox']
    z=g['mutation']
    row=dict(module=m['module_import'],passed=g['testcase_stats']['passed'],verdict=s['verdict'],runs=s['passed_runs'],
        LC=s['valid_line_coverage_pct'],BC=s['valid_branch_coverage_pct'],q=z['quantum_killed'],nq=z['quantum_fixed_mutants'],
        total=z['killed_total'],n=len(pool),alert=spec['alert'],calls=len(b.get('return_probe',[])),contexts=dict(Counter(groups(b.get('return_probe',[])).values())))
    print(row,flush=True)
    return row
with patch('return_probe.instrument',instrument),ThreadPoolExecutor(2) as pool:
    atomic_json(out/'summary.json',list(pool.map(audit,targets)))
