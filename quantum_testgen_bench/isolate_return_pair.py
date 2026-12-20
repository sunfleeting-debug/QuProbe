"""Post-hoc diagnostics, kept apart from generated scores."""
import ast,sys,json
from concurrent.futures import ThreadPoolExecutor
from dev_return_pair import ROOT,MOD,NAME,FOLDER,read,atomic_text,atomic_json
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec

root=ROOT/sys.argv[1]
out=root/'posthoc'
def run(arm):
    tree=ast.parse((root/arm/'suite.py').read_text(encoding='utf8'))
    if arm=='on':
        fn,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_qsc_r1_vjp1_3d_batched_imag_')]
        tree.body.remove(fn)
        tag='without_vjp1_only'
    else:
        original=ast.parse((out/'test_off_original.py').read_text(encoding='utf8'))
        fn,=[n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='test_qsc_r1_vjp_batched']
        original_helper,=[n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='_rand_dm']
        helper,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_rand_dm']
        assert ast.dump(original_helper)==ast.dump(helper)
        call,=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=='_compute_fidelity_vjp0' and ast.unparse(n.args[0])=='rho0']
        assert ast.unparse(call.args[2])=='1.0'
        call.args[2]=ast.parse('np.ones(len(rho0))',mode='eval').body
        tree.body.append(fn)
        tag='off_with_vector_weight'
    code=ast.unparse(tree)
    atomic_text(out/(tag+'.py'),code)
    mutants=read(FOLDER/'exp2_frozen_mutants.json')[NAME]
    g=grade_test_suite(code,MOD,[MutantSpec(**x) for x in mutants])
    atomic_json(out/(tag+'.json'),json.loads(json.dumps(g,default=list)))
    print(tag,g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)

with ThreadPoolExecutor(2) as pool:
    list(pool.map(run,['off','on']))
