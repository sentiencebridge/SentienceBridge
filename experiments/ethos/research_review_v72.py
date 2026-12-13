"""V72: reject stale approval receipts on a new independently retained head."""
import json
from research_review_v71 import Gate
def main():
 g=Gate(2);a='a'*64;b='b'*64
 p=dict(kind='research_proposal',digest=a,question='Which evidence is missing?',authority=False,requires_owner_approval=True,max_external_calls=0)
 r=g.submit(p,{a});assert r and g.inspect(r,{a})
 assert g.inspect(r,{b}) is None
 assert g.submit(p,{b}) is None
 s=g.submit(dict(p,digest=b),{b});assert s and g.inspect(s,{b})
 assert g.inspect(dict(s,evidence_digest=a),{a}) is None
 assert g.inspect(dict(s,authority=True),{b}) is None
 assert g.submit(dict(p,digest='c'*64),{'c'*64}) is None
 print(json.dumps(dict(protocol='ethos-v72',stale_or_tampered_denied=5,accepted=2,authority=False,external_calls=0)))
if __name__=='__main__':main()
