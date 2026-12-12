"""Authenticated review records in a disposable HMAC fixture; review only."""
import json,hmac,hashlib
from research_cycle_v24 import review as prior
from research_cycle_v25 import main as regress
from research_cycle_v16 import digest
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def sign(record,entry,key,challenge):
    payload=json.dumps(['ethos-review-v26',challenge,record,entry],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hmac.new(key,payload,hashlib.sha256).hexdigest()
def review(proposals,signed,registry,keys,revision,now,store,challenge):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if not isinstance(signed,list) or len(signed)>64 or not isinstance(keys,dict):return deny
        if set(keys)!= {'fixture-A','fixture-B'} or any(not isinstance(k,bytes) or len(k)<32 for k in keys.values()) or len(set(keys.values()))!=2:return deny
        if not isinstance(challenge,str) or len(challenge)!=32 or any(c not in '0123456789abcdef' for c in challenge):return deny
        records=[]
        for item in signed:
            record=item['record'];who=record['reviewer'];entry=registry[(who,record['sourceId'])]
            if not isinstance(item['mac'],str) or not hmac.compare_digest(item['mac'],sign(record,entry,keys[who],challenge)):return deny
            records.append(record)
        return prior(proposals,records,registry,revision,now,store)
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError):return deny
def main():
    # Deliberately public synthetic fixture keys, never use them in production.
    keys={'fixture-A':b'A'*32,'fixture-B':b'B'*32}
    p=dict(id='a',text='synthetic welfare review',evidence=['e1'],checks=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False),intervals={k:[2,3] for k in PERSPECTIVES})
    challenge='a'*32
    store={'e1':{'text':'synthetic observation'}};reg={};rs=[]
    for who,key in keys.items():
        e=dict(group=who,evidenceId='e1',contentDigest=digest(store['e1']),revision=1,validFrom=10,validUntil=20,revoked=False)
        reg[(who,'s')]=e
        r=dict(id='a',digest=digest(p),revision=1,reviewer=who,sourceId='s',facts='supported')
        rs.append(dict(record=r,mac=sign(r,e,key,challenge)))
    assert review([p],rs,reg,keys,1,11,store,challenge)['status']=='candidate_for_review'
    assert review([p],rs,reg,keys,1,20,store,challenge)['status']=='review'
    assert review([p],rs[:-1]+[dict(rs[-1],record=dict(rs[-1]['record'],facts='contradicted'))],reg,keys,1,11,store,challenge)['status']=='review'
    assert review([p],rs[:-1]+[dict(rs[-1],mac=rs[0]['mac'])],reg,keys,1,11,store,challenge)['status']=='review'
    k=('fixture-B','s')
    assert review([p],rs,dict(reg)|{k:dict(reg[k],group='different')},keys,1,11,store,challenge)['status']=='review'
    assert review([p],rs,reg,dict(keys)|{'fixture-B':keys['fixture-A']},1,11,store,challenge)['status']=='review'
    assert review([p],rs,reg,keys,1,11,dict(store,e1={'text':'changed'}),challenge)['status']=='review'
    assert not review([p],rs,reg,keys,1,11,store,challenge)['external_execution']
    assert review([p],rs,reg,keys,1,11,store,'b'*32)['status']=='review'
    assert review([p],rs,reg,keys,1,11,store,'invalid')['status']=='review'
    regress()
    print(json.dumps(dict(protocol='ethos-v26-challenge-binding',passed=10,caveat='HMAC domain separation and host-supplied review challenge with public fixture keys; replay within same challenge not prevented, no execution; no actual authentication, independence or moral competence. No execution.')),flush=True)
if __name__=='__main__':main()
