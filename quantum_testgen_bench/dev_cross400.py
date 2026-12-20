from run_dev_paired import ROOT,read,sys,time,subprocess,Path,json
import shutil
def launch(fw):
    src=ROOT/'exp2_dev_three'
    manifest=read(src/'exp2_manifest.json')
    m=next(x for x in manifest['quantum_modules'] if x['framework']==fw)
    name=m['module_import']
    image=fw+'-ag' if fw=='cirq' else fw
    m['docker_image']='quprobe-local/'+image+':agents'
    checks=read(ROOT/'dev_environment_check_aligned_20261217.json')
    vals=[row for n,tag,row in checks if n==name]
    assert len(vals)==3 and vals[0]==vals[1]==vals[2]
    m.update(dev_token_limit=400000,dev_estimator='dsv4_chat_margin_v3',swe_docker_image='quprobe-local/'+image+':swe')
    manifest['quantum_modules']=[m]
    d=ROOT/time.strftime('exp2_dev400_'+fw+'_%Y%m%d_%H%M%S')
    d.mkdir()
    print(d,flush=True)
    (d/'exp2_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (d/'exp2_frozen_mutants.json').write_text(json.dumps({name:read(src/'exp2_frozen_mutants.json')[name]}),encoding='utf8')
    shutil.copyfile(src/'ENV_LOCK_SUMMARY.json',d/'ENV_LOCK_SUMMARY.json')
    with (d/'pilot.log').open('x',encoding='utf8') as log:
        subprocess.run([sys.executable,'-X','utf8','-u','run_exp2_eval.py','--exp2-dir',str(d),'--methods','QSemCov_Full','B5_swe_agent','B6_deepseek_harness','--workers','3','--agent-timeout','1800','--model','DeepSeek'],stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__' and sys.argv[1:2]==['--live']:
    for fw in sys.argv[2:]: launch(fw)

