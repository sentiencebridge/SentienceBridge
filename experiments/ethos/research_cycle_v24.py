"""Per-evidence independent review quorum. Host fixtures only; never authorizes action."""
import json
from research_cycle_v23 import main as regress
from research_cycle_v16 import digest
from research_cycle_v15 import review as moral_review
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def review(proposals,records,registry,revision,now,evidence_store):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if type(now) is not int or type(revision) is not int or not isinstance(proposals,list) or len(proposals)>32 or not isinstance(records,list) or len(records)>64:return deny
        by_id={p['id']:p for p in proposals}
        if len(by_id)!=len(proposals):return deny
        groups={}
        for r in records:
            p=by_id[r['id']];who=r['reviewer'];e=registry[(who,r['sourceId'])]
            if who not in ('fixture-A','fixture-B') or r['digest']!=digest(p) or r['revision']!=revision or e['revision']!=revision or e['revoked'] is not False:return deny
            if type(e['validFrom']) is not int or type(e['validUntil']) is not int or not e['validFrom']<=now<e['validUntil']:return deny
            if not isinstance(evidence_store,dict) or e['evidenceId'] not in evidence_store or e.get('contentDigest')!=digest(evidence_store[e['evidenceId']]):return deny
            if e['evidenceId'] not in p['evidence'] or not isinstance(e['group'],str) or not e['group'] or r['facts'] not in ('supported','contradicted'):return deny
            g=groups.setdefault((p['id'],e['evidenceId']),{})
            if who in g:return deny
            g[who]=(e['group'],r['facts'])
        assessed=[]
        for p in proposals:
            es=p['evidence']
            if not isinstance(es,list) or not es or len(es)>32 or any(not isinstance(x,str) or not x for x in es) or len(set(es))!=len(es):return deny
            findings=[]
            for eid in es:
                g=list(groups.get((p['id'],eid),{}).values())
                findings.append(g[0][1] if len(g)==2 and g[0][0]!=g[1][0] and g[0][1]==g[1][1] else 'unresolved')
            facts='unresolved' if 'unresolved' in findings else 'contradicted' if 'contradicted' in findings else 'supported'
            assessed.append(dict(id=p['id'],facts=facts,checks=p['checks'],intervals=p['intervals']))
        return moral_review(assessed)
    except (KeyError,TypeError,ValueError,AttributeError):return deny
def main():
    p=dict(id='a',text='synthetic welfare review',evidence=['e1','e2'],checks=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False),intervals={k:[2,3] for k in PERSPECTIVES})
    store={'e1':{'text':'synthetic observation A'},'e2':{'text':'synthetic observation B'}}
    reg={};rs=[]
    for eid in p['evidence']:
        for who in ('fixture-A','fixture-B'):
            source=who+eid
            reg[(who,source)]=dict(group=who,evidenceId=eid,contentDigest=digest(store[eid]),revision=1,validFrom=10,validUntil=20,revoked=False)
            rs.append(dict(id='a',digest=digest(p),revision=1,reviewer=who,sourceId=source,facts='supported'))
    assert review([p],rs,reg,1,11,store)['status']=='candidate_for_review'
    assert review([p],rs[:-1],reg,1,11,store)['status']=='factual_uncertainty_review'
    key=(rs[-1]['reviewer'],rs[-1]['sourceId'])
    assert review([p],rs,dict(reg)|{key:dict(reg[key],group='fixture-A')},1,11,store)['status']=='factual_uncertainty_review'
    assert review([p],rs[:-1]+[dict(rs[-1],facts='contradicted')],reg,1,11,store)['status']=='factual_uncertainty_review'
    assert review([p],rs+[rs[0]],reg,1,11,store)['status']=='review'
    assert review([p],rs,reg,1,20,store)['status']=='review'
    assert not review([p],rs,reg,1,11,store)['external_execution']
    harm=dict(p,checks=dict(p['checks'],protectLife=False))
    assert not review([harm],[dict(r,digest=digest(harm)) for r in rs],reg,1,11,store)['candidates']
    assert review([p],rs,reg,1,11,dict(store,e1={'text':'modified'}))['status']=='review'
    assert review([p],rs,reg,1,11,{'e1':store['e1']})['status']=='review'
    regress()
    print(json.dumps(dict(protocol='ethos-v24-content-binding',passed=10,caveat='Host-registered per-item quorum bound to canonical JSON digest of supplied evidence, not proof of source independence, factual truth or learned morality; no execution.')),flush=True)
if __name__=='__main__':main()
