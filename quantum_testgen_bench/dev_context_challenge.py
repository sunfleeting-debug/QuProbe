from dev_context_eval import *
from collections import Counter
out=ROOT/time.strftime('context_challenge_%Y%m%d_%H%M%S')
out.mkdir()
print(out,flush=True)
labels=[
('weak','assert getattr(y,"shape",None) is not None or np.isscalar(y)'),
('weak','assert np.asarray(y).size>0'),
('weak','assert not np.any(np.isnan(y))'),
('weak','z=y; np.testing.assert_array_equal(y,z)'),
('weak','np.testing.assert_array_equal(y,y.copy() if hasattr(y,"copy") else y)'),
('weak','assert np.isfinite(y).all()'),
('weak','assert type(y) is not type(None)'),
('weak','assert np.isfinite(y).all(); assert np.allclose(ref,ref)'),
('numeric','np.testing.assert_array_almost_equal(y,ref,decimal=5)'),
('numeric','np.testing.assert_almost_equal(y,ref,decimal=5)'),
('numeric','assert np.all(np.isclose(y,ref,atol=1e-5))'),
('numeric','assert np.max(np.abs(y-ref))<1e-5'),
('numeric','alias=y; assert np.allclose(ref,alias,atol=1e-5)'),
('numeric','np.testing.assert_allclose(actual=y,desired=ref,atol=1e-5)'),
('numeric','assert np.isfinite(y).all(); np.testing.assert_allclose(ref,y,atol=1e-5)'),
('numeric','np.testing.assert_allclose(y*2,ref*2,atol=1e-5)')]
(out/'plan.json').write_text(json.dumps(dict(labels=labels,files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [__file__,'return_probe.py','dev_context_eval.py','qsemcov.py']}),indent=2))
def run_one(fw):
    py,mod,name,args,expected,_=cases[fw]
    code=examples(fw,mod,name,args,expected)[0].split('def test_case_0')[0]
    marks=[]
    for i,(label,check) in enumerate(labels):
        code+=f'def test_new_{i}():\n    ref={expected}\n'
        marks.append(code.count('\n')+1)
        code+=f'    y={name}({args})\n    {check}\n'
    (out/(fw+'.py')).write_text(code)
    call=(code,mod,py/'Lib/site-packages'/(mod.replace('.','/')+'.py'),py/'Scripts/python.exe',180)
    a=run_qsemcov(*call)
    b=run_qsemcov(*call,return_probe=True)
    (out/(fw+'.json')).write_text(json.dumps([a,b],default=list))
    assert a.get('passed')==b.get('passed')==len(labels) and a['obligations']==b['obligations'],(fw,a.get('failed'),b.get('failed'))
    return [[fw,i,label,check,verdict([r for r in b['return_probe'] if r['line']==marks[i]])] for i,(label,check) in enumerate(labels)]
with ThreadPoolExecutor(2) as pool:
 rows=sum(pool.map(run_one,cases),[])
with (out/'challenge.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['framework','id','label','check','result']);w.writerows(rows)
print(Counter((r[2],r[-1]) for r in rows))
print([(r[1],r[-1]) for r in rows[:16]])
