"""Delivery diagnostics only. Never retain raw messages or credentials."""
import json,sys,time,ast,hashlib
from pathlib import Path
from agent_relay import SuiteSnapshots,provider,relay
from run_exp1_v3_baselines import run_B5_swe_agent
from run_exp2_eval import load_env
from dev_observation import ROOT,folders,read,atomic_json,atomic_text
from token_guard import Guard

class Trace(SuiteSnapshots):
    def __init__(self):
        super().__init__()
        self.states=[]
    def observe(self,src,name='test_generated.py'):
        super().observe(src,name)
        if not src:status='unavailable'
        elif src.strip()=='# Write pytest unit tests below.':status='placeholder'
        else:
            try:
                tree=ast.parse(src)
                status='tests' if any(isinstance(n,ast.FunctionDef) and n.name.startswith('test') for n in ast.walk(tree)) else 'no_tests'
            except SyntaxError:status='syntax_error'
        self.states.append((status,len(src or '')))

def classify(body):
    last=body['messages'][-1]
    text=str(last.get('content','')).lower() if last.get('role')=='tool' else ''
    flags=[word for word in ['error','not found','already exists','invalid','traceback','permission denied','passed','failed','no tests ran','write pytest unit tests below','no such file','not unique','does not exist','syntaxerror'] if word in text]
    return flags

def run_delivery(mod,root,mode):
    assert mode in ('original','early')
    root.mkdir()
    print(root,flush=True)
    env=load_env(Path('.env'))
    upstream=provider(env['OPENAI_BASE_URL'],env['OPENAI_API_KEY'])
    snap=Trace()
    guard=Guard(60000,estimator='dsv4_chat_margin_v3')
    actions=[]
    def send(body):
        raw=upstream(body)
        if not body.get('stream'):
            try:
                message=json.loads(raw)['choices'][0]['message']
                calls=[]
                for tool in message.get('tool_calls') or []:
                    fn=tool['function']
                    args=json.loads(fn['arguments'])
                    command=args.get('command','')
                    op=command.split()[0] if command.split() else ''
                    calls.append(dict(tool=fn['name'],op=op if op in ['view','create','str_replace','insert','cat','ls','pwd','sed','python','python3','echo','pytest','head','tail','grep','cd'] else 'other',
                        target='test_generated.py' in str(args),length=len(str(args))))
                actions.append(dict(step=len(actions)+1,previous=classify(body),state=snap.states[-1],calls=calls))
            except Exception:actions.append(dict(step=len(actions)+1,parse_error=True))
            atomic_json(root/'actions.json',actions)
        return raw
    kwargs={} if mode=='original' else dict(early_delivery=True)
    atomic_json(root/'plan.json',dict(module=mod['module_import'],limit=guard.limit,seconds=300,mode=mode,
        files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['dev_swe_delivery.py','run_exp1_v3_baselines.py','sweagent_testgen.yaml','swe_launch.py']}))
    with relay(guard,'DeepSeek',send,snap,root/'ledger.json') as (port,ticket):
        code,meta=run_B5_swe_agent(Path(mod['module_path']).read_text(encoding='utf8'),mod['module_import'],mod['swe_docker_image'],
            f'http://127.0.0.1:{port}/v1',ticket,'DeepSeek',timeout_sec=300,snapshots=snap,**kwargs)
    atomic_text(root/'suite.py',code)
    result=dict(states=snap.states,chars=len(code),exit=meta['exit_status'],timed_out=meta['timed_out'],audit=guard.audit(guard.used),
                leakage=meta.get('leakage_detected'),wall=meta['gen_wall_sec'],rc=meta['rc'])
    atomic_json(root/'summary.json',result)
    print(result['exit'],len(code),guard.used,flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    mod,=read(folders[1]/'exp2_manifest.json')['quantum_modules']
    run_delivery(mod,ROOT/time.strftime('swe_delivery_'+mode+'_%Y%m%d_%H%M%S'),mode)
