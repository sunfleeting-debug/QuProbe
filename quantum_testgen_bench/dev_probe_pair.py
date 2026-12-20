"""Offline replay of an existing batch comparison and its deletion control."""
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dev_observation import ROOT, folders, read
from qsemcov import run_qsemcov
from return_probe import verdict, evidence


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    source=ROOT/'batch_pair_20261217_175721'
    out=ROOT/time.strftime('probe_pair_%Y%m%d_%H%M%S')
    out.mkdir()
    print(out,flush=True)
    module,=read(folders[3]/'exp2_manifest.json')['quantum_modules']
    with (source/'hashes.csv').open(encoding='utf-8-sig') as f:
        hashes={Path(r['Path']):r['Hash'].lower() for r in csv.DictReader(f)}
    jobs={}
    for arm in ('off','on'):
        for variant in ('full','diagnostic_without_batch'):
            path=source/arm/('' if variant=='full' else variant)/'suite.py'
            assert sha(path)==hashes[path]
            jobs[arm,variant]=path
    files=[*jobs.values(),Path(__file__),Path('return_probe.py'),Path('qsemcov.py'),Path(module['module_path'])]
    (out/'plan.json').write_text(json.dumps(dict(target='_compute_fidelity_vjp0',inputs=['3D-imag','3D-imag','1D-real'],
        expected=dict(full='comparison',diagnostic_without_batch='flag'),hashes={str(p):sha(p) for p in files}),indent=2))
    plan=read(out/'plan.json')

    def run(job):
        arm,variant=job
        args=(jobs[job].read_text(encoding='utf8'),module['module_import'],Path(module['module_path']),Path(module['target_python']),180)
        a=run_qsemcov(*args)
        b=run_qsemcov(*args,return_probe=True)
        (out/f'{arm}_{variant}.json').write_text(json.dumps([a,b],default=list))
        assert a.get('passed') and a['passed']==b['passed'] and not (a['failed'] or b['failed'])
        assert a['obligations']==b['obligations']
        records=[r for r in b['return_probe'] if r['api']==plan['target'] and r['inputs']==plan['inputs']]
        result=verdict(records)
        return dict(arm=arm,variant=variant,passed=b['passed'],sem_pct=b['qsemcov_pct'],
                    result=result,expected=plan['expected'][variant],
                    details=[(r['line'],evidence(r),r['indices']) for r in records])
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(run,jobs))
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:print(row)


if __name__=='__main__':
    main()
