"""Stage isolated candidate inputs and cost estimates. No live API calls."""
from fair_preflight import ROOT,read,sha,Path,csv,json,subprocess
import sys,shutil
from statistics import mean
def main():
    run=ROOT/sys.argv[1]
    assert run.resolve().parent==ROOT and run.name.startswith('fair_preflight_')
    audit=read(run/'environment.json')
    assert all(sha(ROOT/p)==h for p,h in read(run/'inputs.json').items())
    src=ROOT/'exp2_local_inputs'
    manifest=read(src/'exp2_manifest.json')
    rows=list(csv.DictReader((run/'matrix.csv').open(encoding='utf-8-sig')))
    assert len(rows)==60 and len({(x['module'],x['method']) for x in rows})==60 and all(x['env_ok']=='True' for x in rows)
    images={}
    for m in manifest['quantum_modules']:
        name=m['module_import']
        fw=m['framework']
        refs={}
        for tag in ['agents','swe']:
            ref='quprobe-local/'+dict(cirq='cirq-ag',qutip='qutip-plot',pennylane='pennylane-plot').get(fw,fw)+':'+tag
            if ref not in images:
                images[ref]=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',ref],text=True).strip()
            r,=[r for r in audit if r['framework']==fw and r['tag']==tag]
            assert r['image']==images[ref] and name in r['modules']
            refs[tag]=ref
        m.update(docker_image=refs['agents'],swe_docker_image=refs['swe'],dev_token_limit=400000,dev_estimator='dsv4_chat_margin_v3')
    out=run/'candidate'
    out.mkdir()
    (out/'exp2_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    shutil.copyfile(src/'exp2_frozen_mutants.json',out/'exp2_frozen_mutants.json')
    (out/'local_image_ids.json').write_text(json.dumps(images,indent=2))
    history=list(csv.DictReader((ROOT/'dev400_audit_20261217/scores.csv').open()))
    costs=[]
    for method in sorted({x['method'] for x in rows}):
        sample=[x for x in history if x['method']==method]
        assert len(sample)==4
        costs.append(dict(method=method,tasks=20,estimated_tokens=round(20*mean(int(x['tokens']) for x in sample)),
                          cap=8000000,serial_generation_hours=round(20*mean(float(x['wall']) for x in sample)/3600,2)))
    with (run/'budget.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(costs[0]))
        w.writeheader()
        w.writerows(costs)
    print(costs)
    print('Estimate',sum(c['estimated_tokens'] for c in costs))
    (run/'candidate_hashes.json').write_text(json.dumps({str(f.relative_to(run)):sha(f) for f in run.rglob('*') if f.is_file() and f.suffix in ('.csv','.json')},indent=2))
if __name__=='__main__':main()
