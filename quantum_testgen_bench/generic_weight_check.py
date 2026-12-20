"""Post-hoc, local-only test of the scalar-to-vector explanation."""
import ast,sys,json
from dev_return_extension import ROOT,MOD,NAME,FOLDER,read,atomic_text,atomic_json
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec

d=ROOT/sys.argv[1]/'generic'
raw=ast.parse((d/'test_raw.py').read_text(encoding='utf8'))
final=ast.parse((d/'suite.py').read_text(encoding='utf8'))
def fn(tree,name):
    item,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    return item

assert ast.dump(fn(raw,'_rand_dm'))==ast.dump(fn(final,'_rand_dm'))
case=fn(raw,'test_qsc_r1_vjp_batched_shapes')
call,=[n for n in ast.walk(case) if isinstance(n,ast.Call) and ast.unparse(n.func)=='_compute_fidelity_vjp0' and ast.unparse(n.args[0])=='dm0']
assert ast.unparse(call.args[2])=='1.0'
call.args[2]=ast.parse('np.ones(len(dm0))',mode='eval').body
final.body.append(case)
code=ast.unparse(final)
atomic_text(d/'posthoc_weight.py',code)
mutants=read(FOLDER/'exp2_frozen_mutants.json')[NAME]
g=grade_test_suite(code,MOD,[MutantSpec(**x) for x in mutants])
atomic_json(d/'posthoc_weight.json',json.loads(json.dumps(g,default=list)))
print(g['sandbox']['verdict'],g['mutation']['killed_total'],g['mutation']['quantum_killed'],flush=True)
