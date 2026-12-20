from run_dev_paired import *
import hashlib
src=ROOT/'exp2_dev_three'
mods=read(src/'exp2_manifest.json')['quantum_modules']
probe="""import importlib,hashlib,sys,json,importlib.util
from pathlib import Path
p=Path(importlib.import_module(sys.argv[1]).__file__)
print(json.dumps([hashlib.sha256(p.read_text(encoding='utf8').encode()).hexdigest(),[x for x in ['jax','torch','tensorflow','autograd'] if importlib.util.find_spec(x)]]))"""
def check(pair):
 m,tag=pair
 name=m['module_import']
 cmd=[m['target_python']] if tag=='local' else ['docker','run','--rm','--network','none','--entrypoint','python','quprobe-local/'+m['framework']+('-ag' if m['framework']=='cirq' else '')+':'+tag]
 out=subprocess.check_output(cmd+['-c',probe,name],timeout=100)
 return name,tag,json.loads(out.splitlines()[-1])
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:
  checks=list(pool.map(check,[(m,t) for m in mods for t in ['local','agents','swe']]))
 print(checks)
 (ROOT/'dev_environment_check_aligned_20261217.json').write_text(json.dumps(checks,indent=2))

