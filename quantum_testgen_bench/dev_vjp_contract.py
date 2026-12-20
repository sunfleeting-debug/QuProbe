from dev_oracle_pair import *
from fair_access import before_live
import grade_oracle_pair as grader
import csv
NOTE="""For this scalar-output VJP use B=3 and d=2. grad_out must be a real NumPy vector of shape (B,), not a matrix or a stack of matrices. Use distinct nonzero weights and scalar weights for the separate calls. Construct positive definite complex inputs by adding identity to each Gram matrix before trace normalization. Verify full output shape and every matrix entry against the separate calls. This test is for batch consistency only. Do not mix in finite differences or alternative gradient conventions."""
if __name__=="__main__" and sys.argv[1:]==["--live"]:
    before_live()
    e=r.load_env(r.BENCH_DIR/".env")
    fw="pennylane"
    _,m,body=data(fw)
    fn,case=CASES[fw][1:]
    prompt=f"""Write exactly one self-contained pytest test for {fn} on {case}. Import {fn} from {m['module_import']}. Use numpy, assert quantitative numerical correctness with appropriate tolerance. No mocking, patching, skips, file or network access. Return only a python fenced code block.
{body}
"""+HINT+"\n"+NOTE
    root=ROOT/time.strftime("vjp_contract_%Y%m%d_%H%M%S")
    root.mkdir()
    jobs=[(fw,seed,"contract") for seed in (42,43,44)]
    atomic_json(root/"plan.json",dict(jobs=jobs,hint=HINT,extra=NOTE,temperature=0.2,limit=6000,max_tokens=2048,reference="oracle_pair_20261218_232606"))
    print(root,flush=True)
    for _,seed,arm in jobs:
        d=root/f"{fw}_{seed}_{arm}"
        d.mkdir()
        current.set(Archive(d,uuid.uuid4().hex))
        client=r.BudgetedLLMClient(e["OPENAI_BASE_URL"],e["OPENAI_API_KEY"],"DeepSeek",max_calls=1,temperature=0.2,seed=seed,max_tokens=2048)
        with budget_job(dict(dev_token_limit=6000,dev_estimator="dsv4_chat_margin_v3"),FULL) as guard:
            reply=client.chat([dict(role="user",content=prompt)])
            audit=guard.audit(client.prompt_tokens+client.completion_tokens)
            code=r.extract_python_code(reply)
            (d/"candidate.py").write_bytes(code.encode())
            atomic_json(d/"generation.json",dict(audit=audit,sha=r.sha256_str(code),prompt=r.sha256_str(prompt),models=sorted(client.returned_models)))
            print(seed,audit["used"],len(code),flush=True)
