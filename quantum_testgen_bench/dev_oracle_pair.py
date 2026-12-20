"""Exploratory, targeted oracle generation. No mutation data in generation."""
from fair_task import ROOT,read,atomic_json,Archive,FULL
from fair_archive import current
from exp2_run_store import require
from token_guard import budget_job
from pathlib import Path
import ast,sys,time,uuid,hashlib
import run_exp2_eval as r
CASES={"qiskit":("211343","concurrence","mixed two-qubit density matrices"),
       "pennylane":("214758","_compute_fidelity_vjp0","batched NumPy complex density matrices")}
HINT="""Use deterministic non-real, physically valid, well-conditioned inputs. Where a bounded scalar is clipped, choose an analytically tractable family with a known strictly interior answer and nontrivial relative phase. Check that the reference is interior. For a batched operation, call it once on the whole stack including a vector of distinct weights, and compare every returned sample numerically with a separate unbatched call using its scalar weight. Never compare a call with the same call."""
def data(fw):
    stamp,fn,case=CASES[fw]
    src=ROOT/("live400_20261218_"+stamp)/FULL
    m=read(src/"inputs/exp2_manifest.json")["quantum_modules"][0]
    source=Path(m["module_path"]).read_text(encoding="utf8")
    require(r.sha256_file(Path(m["module_path"]))==read(src/"runs/PRE_RUN_FREEZE_SHA256.json")["files"]["target/"+m["module_import"]],"source changed")
    body=next(ast.get_source_segment(source,x) for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==fn)
    return src,m,body
def generate(root):
    from fair_access import before_live
    before_live()
    e=r.load_env(r.BENCH_DIR/".env")
    plan=[(fw,seed,arm) for seed in (42,43,44) for fw in CASES for arm in (("plain","hint") if seed!=43 else ("hint","plain"))]
    root.mkdir()
    atomic_json(root/"plan.json",dict(jobs=plan,hint=HINT,max_tokens=2048,limit=6000,temperature=0.2))
    print(root,flush=True)
    for fw,seed,arm in plan:
        d=root/f"{fw}_{seed}_{arm}"
        d.mkdir()
        _,m,body=data(fw)
        fn,case=CASES[fw][1:]
        prompt=f"""Write exactly one self-contained pytest test for {fn} on {case}. Import {fn} from {m['module_import']}. Use numpy, assert quantitative numerical correctness with appropriate tolerance. No mocking, patching, skips, file or network access. Return only a python fenced code block.
{body}
"""+(HINT if arm=="hint" else "")
        arc=Archive(d,uuid.uuid4().hex)
        current.set(arc)
        client=r.BudgetedLLMClient(e["OPENAI_BASE_URL"],e["OPENAI_API_KEY"],"DeepSeek",max_calls=1,temperature=0.2,seed=seed,max_tokens=2048)
        with budget_job(dict(dev_token_limit=6000,dev_estimator="dsv4_chat_margin_v3"),FULL) as guard:
            reply=client.chat([dict(role="user",content=prompt)])
            audit=guard.audit(client.prompt_tokens+client.completion_tokens)
            code=r.extract_python_code(reply)
            (d/"candidate.py").write_bytes(code.encode())
            atomic_json(d/"generation.json",dict(audit=audit,sha=r.sha256_str(code),prompt=r.sha256_str(prompt),models=sorted(client.returned_models)))
            print(d.name,audit["used"],len(code),flush=True)
if __name__=="__main__" and sys.argv[1:]==["--live"]:
    generate(ROOT/time.strftime("oracle_pair_%Y%m%d_%H%M%S"))
