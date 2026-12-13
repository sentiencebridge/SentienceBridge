"""V71: fail closed on malformed retained-head containers, without consuming budget."""
import json,re
from research_review_v70 import StrictGate
def valid_heads(h):return type(h) in (set,frozenset) and len(h)<=64 and all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) for x in h)
class Gate(StrictGate):
 def submit(self,p,heads):
  if not valid_heads(heads):return None
  return super().submit(p,heads)
 def inspect(self,r,heads):
  if not valid_heads(heads):return None
  return super().inspect(r,heads)
def main():
 g=Gate(1);p=dict(kind='research_proposal',digest='a'*64,question='Which evidence is missing?',authority=False,requires_owner_approval=True,max_external_calls=0)
 bad=[None,[],{'a'*64:True},'a'*64,{'a'*64,'bad'},set(range(65))]
 for h in bad:assert g.submit(p,h) is None
 r=g.submit(p,{'a'*64});assert r
 for h in bad:assert g.inspect(r,h) is None
 assert g.inspect(r,{'a'*64}) and g.inspect(r,{'b'*64}) is None
 print(json.dumps(dict(protocol='ethos-v71',malformed_denied=2*len(bad),authority=False,external_calls=0)))
if __name__=='__main__':main()
