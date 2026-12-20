"""Post-hoc checks on copies only. No model access."""
import ast,csv,json,sys,subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
from dev_return_pair import ROOT,MOD,ARMS,NAME,FOLDER,read,atomic_json,atomic_text,digest,hashes
from run_phase3_baselines import extract_python_code
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec

root=ROOT/sys.argv[1]
plan=read(root/'plan.json')
assert hashes()==plan['hashes']
out=root/'posthoc'
out.mkdir()
msgs={a:read(root/a/'messages.json') for a in ARMS}
assert msgs['off'][0]==msgs['on'][0] and msgs['on'][1]['content']==msgs['off'][1]['content']+'\n'+plan['feedback']
rows=[]
for a in ARMS:
    d=root/a
    r=read(d/'response.json')
    assert r['request']==digest(msgs[a])==plan['requests'][a]
    assert r['stats']['calls_used']==1 and r['audit']['events'][0]['cap']==plan['cap']
    h=read(d/'generation.json')
    assert h['base_hash']==plan['base_hash'] and h['enable_equiv_gate']
    g=read(d/'score.json')
    s,m=g['sandbox'],g['mutation']
    assert s['verdict']=='VALID_PASS' and s['passed_runs']==3 and not s['flaky']
    rows.append(dict(feedback=a,passed=g['testcase_stats']['passed'],added=r['stats']['total_tokens'],total=h['total_tokens'],
        detected=m['killed_total'],quantum=m['quantum_killed'],LC=s['valid_line_coverage_pct'],BC=s['valid_branch_coverage_pct'],
        sem=h['qsemcov_final_pct'],remaining=bool(h['remaining']),gate=h['round_logs'][0]['equiv_gate_status']))
with (root/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

def raw():
    path=out/'test_off_original.py'
    atomic_text(path,extract_python_code(read(root/'off/response.json')['text']))
    result=subprocess.run([MOD['target_python'],'-m','pytest','-q','--tb=short','-p','no:cacheprovider',str(path),'-k','test_qsc_r1_vjp_batched'],capture_output=True,encoding='utf8',errors='replace',timeout=120)
    atomic_text(out/'off_trace.txt',result.stdout+result.stderr)
    print(result.returncode,result.stdout[-950:],flush=True)

def remove(k):
    tree=ast.parse((root/'on/suite.py').read_text(encoding='utf8'))
    removed=[n for n in tree.body if isinstance(n,ast.FunctionDef) and any(n.name.startswith('test_qsc_r1_vjp'+str(i)+'_3d_batched_imag_') for i in range(k))]
    assert len(removed)==k
    for n in removed:tree.body.remove(n)
    code=ast.unparse(tree)
    atomic_text(out/f'without_{k}.py',code)
    mutants=read(FOLDER/'exp2_frozen_mutants.json')[NAME]
    g=grade_test_suite(code,MOD,[MutantSpec(**x) for x in mutants])
    atomic_json(out/f'without_{k}.json',json.loads(json.dumps(g,default=list)))
    print('removed',k,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

with ThreadPoolExecutor(3) as pool:
    futures=[pool.submit(raw),pool.submit(remove,1),pool.submit(remove,2)]
    for fut in futures:fut.result()
