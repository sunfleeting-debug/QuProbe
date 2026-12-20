from dev_exception_pair import mod,read,folder,module,ROOT
from unittest.mock import patch
import run_exp2_eval as ev
import time,hashlib,json
state=read(folder/'runs_deepseek'/'BASE'/(module+'.state.json'))
rows=[]
for reuse in [False,True]:
    prompts=[]
    def chat(self,msgs):
        self.calls_used+=1
        prompts.append(hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest())
        return ''
    with patch.object(ev.BudgetedLLMClient,'chat',chat),patch.object(ev,'_strict_merge',wraps=ev._strict_merge) as merge:
        t=time.perf_counter()
        code,meta=ev.run_p3_qsemcov(dict(mod,dev_reuse_merge=reuse,dev_exception_focus=True),state,'http://localhost','unused','DeepSeek')
        rows.append(dict(reuse=reuse,seconds=round(time.perf_counter()-t,2),merges=merge.call_count,prompts=prompts,suite=hashlib.sha256(code.encode()).hexdigest()))
        print(rows[-1],flush=True)
(ROOT/'dev_exception_pair_20261217_144512'/'merge_check.json').write_text(json.dumps(rows,indent=2))
assert rows[0]['prompts']==rows[1]['prompts'] and rows[0]['suite']==rows[1]['suite'] and len(prompts)==2
