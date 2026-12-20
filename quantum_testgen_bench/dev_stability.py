"""Fixed BASE stability audit. First observation retrospective, two fresh runs."""
from dev_integrated import *
import hashlib
HERE=Path(__file__).resolve()
FIRST=ROOT/"dev_integrated_20261219_111204"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lock():
    import run_exp2_eval as r
    cfg=read(FIRST/"plan.json")
    require(cfg==dict(modules=PLAN,flags=FLAGS,p3_calls=4,cap_with_base=400000,seconds_after_base=1800),"plan drift")
    hashes={}
    for fw in PLAN:
        src,m,mi=inputs(FIRST/fw)
        require(m["dev_token_limit"]==400000,"limit")
        frozen=read(src/"runs/PRE_RUN_FREEZE_SHA256.json")
        base=r.store.load_checkpoint(src/"runs","BASE",mi,frozen["freeze_id"])
        require(base["sha256"]==read(FIRST/fw/"meta.json")["base_sha"],"base")
        pool=read(src/"inputs/exp2_frozen_mutants.json")[mi]
        require(r.store.digest([m,pool])==frozen["module_inputs"][mi],"pool drift")
        hashes[fw]=dict(base=base["sha256"],state=sha(src/"runs/BASE"/(mi+".state.json")),pool=r.store.digest(pool),target=sha(Path(m["module_path"])),prior_grade=sha(FIRST/fw/"grade.json"))
    code={p.name:sha(p) for p in HERE.parent.glob("*.py") if p.stem in "dev_cross_reuse dev_integrated dev_stability run_exp2_eval run_phase3_baselines token_guard deepseek_meter fair_archive fair_deadline exp2_grading exp2_run_store full_suite_gate qsemcov batch_oracle exception_focus interior_focus run_g1_g2_g3_pilot sandbox_runner equiv_fp_eval".split()}
    return dict(plan=cfg,hashes=hashes,code=code,seeds=[42,43,44],first=FIRST.name,temperature=0,model="DeepSeek")
def launch(root):
    from fair_access import before_live
    before_live()
    snapshot=lock()
    root.mkdir()
    atomic_json(root/"freeze.json",snapshot)
    print(root,flush=True)
    for seed in [43,44]:
        require(snapshot==lock(),"changed inputs")
        before_live()
        jobs={}
        for fw in PLAN:
            d=root/str(seed)/fw
            d.mkdir(parents=True)
            atomic_json(d/"task.json",dict(trial=uuid.uuid4().hex,seed=seed))
            jobs[fw]=subprocess.Popen([sys.executable,"-X","utf8","-u",str(HERE),"guard",str(d)])
        status={fw:p.wait() for fw,p in jobs.items()}
        atomic_json(root/str(seed)/"status.json",status)
        require(not any(status.values()),"incomplete wave")
    require(snapshot==lock(),"changed inputs before grade")
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(grade,[root/str(seed)/fw for seed in [43,44] for fw in PLAN]))
if __name__=="__main__":
    if sys.argv[1:]==["--live"]:launch(ROOT/time.strftime("dev_stability_%Y%m%d_%H%M%S"))
    elif len(sys.argv)==3:
        d=Path(sys.argv[2])
        if sys.argv[1]=="guard":
            t=supervise([sys.executable,"-X","utf8","-u",str(HERE),"generate",str(d)],1800)
            atomic_json(d/"boundary.json",t)
            sys.exit(int(t["status"]!="completed"))
        elif sys.argv[1]=="generate":
            import run_exp2_eval as r
            seed=read(d/"task.json")["seed"]
            orig=r.BudgetedLLMClient
            def seeded(*args,**kwargs):
                kwargs["seed"]=seed
                return orig(*args,**kwargs)
            r.BudgetedLLMClient=seeded
            try:generate(d)
            except Exception as e:
                import traceback
                print(d.name,type(e).__name__,[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(e.__traceback__)])
                sys.exit(1)
