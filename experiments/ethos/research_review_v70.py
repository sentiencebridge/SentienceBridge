"""Reject malformed receipts and verify current evidence without consuming another proposal budget."""
import json
from research_review_v69 import Gate
class StrictGate(Gate):
 def inspect(self,r,heads):
  if type(r) is not dict or type(r.get('digest')) is not str or type(r.get('evidence_digest')) is not str or type(heads) not in (set,frozenset):return None
  if r.get('authority') is not False or type(r.get('external_calls')) is not int or r['external_calls']!=0:return None
  return super().inspect(r,heads)
def main():
 g=StrictGate(1);p=dict(kind='research_proposal',digest='a'*64,question='Which evidence is missing?',authority=False,requires_owner_approval=True,max_external_calls=0);r=g.submit(p,{'a'*64});assert r
 for bad in [None,[],dict(r,digest=[]),dict(r,evidence_digest=[]),dict(r,authority=0),dict(r,external_calls=False),dict(r,extra=True)]:assert g.inspect(bad,{'a'*64}) is None
 assert g.inspect(r,{'a'*64}) and g.inspect(r,{'a'*64});assert g.submit(dict(p,question='What conflicts?'),{'a'*64}) is None
 print(json.dumps(dict(protocol='ethos-v70',malformed_denied=7,external_calls=0,authority=False)))
if __name__=='__main__':main()
