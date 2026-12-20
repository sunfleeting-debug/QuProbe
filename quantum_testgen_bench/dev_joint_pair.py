from dev_jax_pair import ROOT, arms, folder, module, generate, score, summarize, read, Path, time, sys, subprocess, ThreadPoolExecutor

def worker(dest):
    dest.mkdir()
    generate(folder,module,"enhanced",dest,backend_focus=True,paired_joint=True)
    meta=read(dest/"generation.json")
    print(dest.name,meta["total_tokens"],meta["llm_error_count"],flush=True)
    if meta["llm_error_count"]:
        raise RuntimeError("upstream error")
    score(dest)

def launch(d):
    subprocess.run([sys.executable,"-X","utf8",__file__,"--worker",str(d)],timeout=1800,check=True)

if __name__=="__main__":
    if sys.argv[1:]==["--live"]:
        root=ROOT/time.strftime("jax_joint_%Y%m%d_%H%M%S")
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
