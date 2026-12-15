"""Read-only cross-check of public run provenance plus independent metric reconstruction."""
import json
import math
import os
import urllib.request
from pathlib import Path

base = 'https://api.github.com/repos/sentiencebridge/SentienceBridge/actions'
root = Path('audit/tracking/research_tracking')
rows = json.loads((root / 'cycle-v97.json').read_text())
supp = json.loads((root / 'cycle-v97-supplement.json').read_text())
pins = supp['provenance']
assert len(pins)==23 and len(rows)==len({r['track'] for r in rows})==19
targets = {r['source_run']:r for r in rows+supp['supplemental_results']}
assert len(targets)==22
assert set(targets) == {q['source_run'] for k,q in pins.items() if k!='mlprevious'}
pins['mlflow'] = dict(source_run=49637714420,commit='09862b35d31154dd0bc0d82ba190387c5f7be795',
                       branch='experiment/workbench-mlflow-v1',workflow='.github/workflows/mlflow-v97-targeted.yml',
                       conclusion='success')


def fetch(path, raw=False):
    req=urllib.request.Request(base+path)
    req.add_unredirected_header('Authorization','Bearer '+os.environ['GH_TOKEN'])
    req.add_unredirected_header('Accept','application/vnd.github+json')
    with urllib.request.urlopen(req,timeout=20) as f:
        data=f.read(2_000_001)
    if len(data)>2_000_000:
        raise ValueError('Unexpected response size')
    return data.decode('utf-8-sig') if raw else json.loads(data)


def records(key,protocol,n):
    run=pins[key]['source_run']
    jobs=fetch(f'/runs/{run}/jobs')['jobs']
    assert len(jobs)==1 and jobs[0]['conclusion']=='success'
    log=fetch('/jobs/'+str(int(jobs[0]['id']))+'/logs',raw=True)
    data=[]
    for line in log.splitlines():
        start=line.find('{"protocol"')
        if start<0:continue
        try:
            value=json.loads(line[start:])
        except ValueError:
            continue
        if value.get('protocol')==protocol:
            data.append(value)
    assert len(data)==n, (key,len(data))
    return data


for name,pin in pins.items():
    rid=pin['source_run']
    assert type(rid) is int
    run=fetch(f'/runs/{rid}')
    assert run['id']==rid and run['event']=='push' and run['status']=='completed'
    assert run['conclusion']==pin['conclusion']=='success'
    assert (run['head_sha'],run['head_branch'],run['path'])==(pin['commit'],pin['branch'],pin['workflow'])
    if rid in targets:
        assert targets[rid]['commit']==run['head_sha']
    print(json.dumps(dict(track=name,verified_run=rid,commit=run['head_sha'])),flush=True)


def check(key,metrics):
    row=targets[pins[key]['source_run']]['metrics']
    for k,v in metrics.items():
        assert math.isclose(row[k],v,abs_tol=1e-10,rel_tol=1e-10),(key,k)


g=records('genesis','genesis-g64-permutation',3)
check('genesis',{arm+'_'+label:sum(r[arm][section]['exact'] for r in g)
                 for arm in ('contrastive','retrieval') for section,label in
                 [('two_update','main'),('retention','retained'),('challenge','shuffle')]})
e=records('eden','eden-v158-occupancy-shift',3)
for arm,label in [('mixed_capacity','mixed'),('learned_null','base')]:
    s=[x['results'][arm+'_sparse'] for x in e]
    check('eden',{label+'_sparse_false_accept':sum(z['false_accept'] for z in s),
                  label+'_sparse_correct':sum(z['correct'] for z in s),
                  label+'_sparse_absence_brier':sum(z['absence_brier']*z['n'] for z in s)/sum(z['n'] for z in s)})
selection=records('gec','bridge-v82c-learned-selector',6)
check('gec',{'paired_'+k:sum(x['results']['paired'][k] for x in selection)
             for k in ('correct','selected','base_correct','n')})
updates=records('ged','bridge-v82d-updates',6)
check('ged',{k:sum(x['results'][k] for x in updates)
             for k in ('soft_correct','recent_correct','absent','false_accept','present','selected_latest')})
import_check=records('mlflow','mlflow-v97',1)[0]
assert import_check['unique_records']==22 and import_check['idempotent']
print(json.dumps(dict(protocol='workbench-v91',verified_runs=len(pins),metric_groups=4,production_writes=0)))
