import sys,time,uuid
from pathlib import Path
from fair_task import ROOT,DSH,SWE,run_guarded,read,Archive
from agent_relay import SuiteSnapshots

if __name__=="__main__":
    if len(sys.argv)==4:
        folder,trial,method=sys.argv[1:]
        snap=SuiteSnapshots(Archive(folder,trial))
        snap.observe("def test_first(): pass")
        snap.observe("def test_last(): assert 1")
        snap.observe("def test_broken(")
        import subprocess
        tag=["--name","quprobe-fair-"+trial] if method==DSH else ["--label","quprobe.swe="+trial]
        subprocess.run(["docker","run","--pull=never","--network=none",*tag,"--entrypoint","python",
                        "quprobe-local/qutip-plot:"+("agents" if method==DSH else "swe"),
                        "-c","import time;print('ready',flush=True);time.sleep(90)"],check=True)
    else:
        for method in [DSH,SWE]:
            trial=uuid.uuid4().hex
            folder=ROOT/("archive_smoke_"+trial)
            folder.mkdir()
            print(method,folder,flush=True)
            timing=run_guarded(dict(method=method,trial=trial,seconds=15),folder,
                               [sys.executable,__file__,str(folder),trial,method])
            assert timing["status"]=="timeout"
            assert read(folder/"recovery.json")["candidate"]["code"]=="def test_last(): assert 1"
            print("recovered",flush=True)
