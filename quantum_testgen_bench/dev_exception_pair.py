from run_dev_paired import ROOT, generate, read, Path, time, sys, subprocess, ThreadPoolExecutor, json
from exp2_run_store import atomic_json
folder=ROOT/'exp2_dev_agents400_v3_20261217_133313'
mod=read(folder/'exp2_manifest.json')['quantum_modules'][0]
module=mod['module_import']

def score(dest):
    from exp2_grading import grade_test_suite
    from quantum_mutator import MutantSpec
    pool=[MutantSpec(**p) for p in read(folder/'exp2_frozen_mutants.json')[module]]
    g=grade_test_suite((dest/'suite.py').read_text(encoding='utf8'),mod,pool)
    atomic_json(dest/'score.json',json.loads(json.dumps(g,default=list)))

def summarize(root):
    rows=[]
    for arm in ['off','on']:
        d=root/arm
        g=read(d/'score.json')
        s=g['sandbox']
        m=g['mutation']
        h=read(d/'generation.json')
        u=read(d/'usage.json')
        assert not u['violations'] and h['total_tokens']==u['observed']==u['charged']<=400000
        assert h['p3_calls_used']==2 and not h['llm_error_count']
        rows.append(dict(arm=arm,base=h['base_hash'],hint=any(x.get('exception_hint') for x in h['qsemcov_logs']),
            total=h['total_tokens'],new=h['total_tokens']-u['initial'],verdict=s['verdict'],
            LC=s['valid_line_coverage_pct'],BC=s['valid_branch_coverage_pct'],all=m['killed_total'],quantum=m['quantum_killed'],
            guards=sorted({271,276}.intersection(s['executed_lines']))))
    assert rows[0]['base']==rows[1]['base']
    atomic_json(root/'comparison.json',rows)
    print(rows)

def worker(dest):
    dest.mkdir()
    generate(folder,module,"original",dest,exception_pair=True)
    meta=read(dest/"generation.json")
    print(dest.name,meta["total_tokens"],meta["llm_error_count"],flush=True)
    if meta["llm_error_count"]:
        raise RuntimeError("upstream error")
    score(dest)
def launch(d):
    subprocess.run([sys.executable,"-X","utf8",__file__,"--worker",str(d)],timeout=1800,check=True)

if __name__=="__main__":
    if sys.argv[1:]==["--live"]:
        root=ROOT/time.strftime("dev_exception_pair_%Y%m%d_%H%M%S")
        root.mkdir()
        print(root,flush=True)
        with ThreadPoolExecutor(2) as pool:
            first=pool.submit(launch,root/"off")
            while not (root/"round1.json").exists():
                if first.done():
                    first.result()
                    raise RuntimeError("no shared checkpoint")
                time.sleep(2)
            print("shared round ready",flush=True)
            second=pool.submit(launch,root/"on")
            first.result()
            second.result()
        summarize(root)
    elif len(sys.argv)==3 and sys.argv[1]=="--worker":
        worker(Path(sys.argv[2]))

