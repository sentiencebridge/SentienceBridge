"""Revalidate a receipt against current evidence; no action authority."""
import json
from research_current_v68 import current
from research_budget_v65 import Review
class Gate:
 def __init__(self,limit=2):self.budget=Review(limit);self.receipts={}
 def submit(self,p,heads):
  r=current(p,heads,self.budget)
  if r:self.receipts[r['digest']]=r.copy()
  return r
 def inspect(self,r,heads):
  if type(r) is not dict or self.receipts.get(r.get('digest'))!=r or r.get('evidence_digest') not in heads:return None
  return dict(r,authority=False,external_calls=0)
def main():
 g=Gate();p=dict(kind='research_proposal',digest='a'*64,question='Which evidence is missing?',authority=False,requires_owner_approval=True,max_external_calls=0);r=g.submit(p,{'a'*64});assert r;assert g.inspect(r,{'a'*64});assert g.inspect(r,{'b'*64}) is None;assert g.inspect(dict(r,authority=True),{'a'*64}) is None;assert g.submit(p,{'a'*64}) is None
 print(json.dumps(dict(protocol='ethos-v69',review_current=True,stale_denied=True,tamper_denied=True,external_calls=0,authority=False)))
if __name__=='__main__':main()
