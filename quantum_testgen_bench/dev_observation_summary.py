from dev_observation import *
root=ROOT/sys.argv[1]
plan=read(root/'plan.json')
rows=[]
pairs=[]
for f in folders:
    m,=read(f/'exp2_manifest.json')['quantum_modules']
    fw=m['framework']
    base=read(f/'runs_deepseek'/'BASE'/(m['module_import']+'.state.json'))
    flags={}
    for arm in ['off','on']:
        d=root/fw/arm
        if not (d/'score.json').exists():
            retry=root/('recovery_'+fw)
            if not (retry/fw/arm/'score.json').exists():continue
            assert read(retry/'plan.json')==plan
            d=retry/fw/arm
        h,g,u=[read(d/(name+'.json')) for name in ['generation','score','usage']]
        assert h['base_hash']==base['generation_sha256'] and h['enable_equiv_gate'] and h['enable_qsemcov']==(arm=='on')
        assert h['p3_calls_used']==len(u['events'])==2 and not h['llm_error_count'] and not u['violations']
        assert u['total']==h['total_tokens']==h['audit']['used']<=plan['limit']
        assert not any(x.get('error') for x in h['qsemcov_logs'])
        s=g['sandbox']; p=g['passing_only_mutation']
        flags[arm]={x['mutant_id']:int(x['killed']) for x in p['details']}
        rows.append(dict(framework=fw,arm=arm,valid=s['verdict'],passed=g['testcase_stats']['passed'],LC=g['passing_only_sandbox']['valid_line_coverage_pct'],BC=g['passing_only_sandbox']['valid_branch_coverage_pct'],k=p['killed_total'],n=p['total_fixed_mutants'],q=p['quantum_killed'],qt=p['quantum_fixed_mutants'],timeouts=p['killed_timeout_count'],new=h['p3_tokens'],total=h['total_tokens'],wall=h['p3_wall_sec'],feedback=sum(x.get('feedback_chars',0) for x in h['qsemcov_logs'])))
        rows[-1]['source']=str(d.relative_to(root))
        print(*rows[-1].values())
    if len(flags)==2:
        assert flags['on'].keys()==flags['off'].keys()
        for k in flags['off']:
            pairs.append(dict(framework=fw,mutant=k,off=flags['off'][k],on=flags['on'][k]))
if len(rows)==8:
    for fname,data in [('comparison',rows),('paired',pairs)]:
        with (root/(fname+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:
            w=csv.DictWriter(file,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for arm in ['off','on']:
        print(arm,{k:round(sum(x[k] for x in rows if x['arm']==arm),3) for k in ['passed','LC','BC','k','n','q','qt','new','total','wall']})
    print([x for x in pairs if x['on']!=x['off']])
