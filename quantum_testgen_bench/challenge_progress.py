from challenge_pair import ROOT,read,sys,csv
d=ROOT/sys.argv[1]
plan=read(d/'plan.json')
rows=[]
for c in plan['candidates']:
    n=c['module']
    for arm in ('off','on'):
        p=d/n/arm
        row=dict(module=n,arm=arm,status='pending',targets=len(c['sites']))
        rows.append(row)
        if not (p/'generation.json').exists():continue
        h=read(p/'generation.json')
        row.update(status='generated',tokens=h['p3_tokens'],calls=h['p3_calls_used'],feedback=sum(x.get('feedback_chars',0) for x in h['qsemcov_logs']))
        if h['llm_error_count'] or h['p3_calls_used']!=2 or h['total_tokens']>plan['limit'] or h['enable_qsemcov']!=(arm=='on') or not h['enable_equiv_gate'] or read(p/'usage.json')['violations']:
            row.update(status='invalid generation')
            continue
        if not (p/'trace.json').exists():continue
        t=read(p/'trace.json')
        if t.get('error') or t.get('failed') or not t.get('passed'):
            row.update(status='invalid trace')
            continue
        hits=0
        for f,l,k in c['sites']:
            base=read(ROOT/'mechanism_replay_20261219_125723/BASE'/(n+'.json'))
            target,=[o for o in base['obligations'] if o['family']==f and o['lineno']==l and (o['status']=='COLLAPSED' or (f=='TDS' and o['missed_keys']==k))]
            x,=[o for o in t['obligations'] if o['family']==f and o['lineno']==l and o['id']==target['id']]
            hits+=int(x['satisfied'])
        row.update(status='traced',resolved=hits)
        if not (p/'score.json').exists():continue
        g=read(p/'score.json')
        row.update(status=g['sandbox']['verdict'],killed=g['mutation']['killed_total'],quantum=g['mutation']['quantum_killed'])
with (d/'progress.csv').open('w',newline='',encoding='utf-8-sig') as out:
    w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r['status']!='pending':print(r)

