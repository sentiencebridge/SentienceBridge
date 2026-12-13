"""Review actual-shaped research proposals only against a separately retained set of evidence digests."""
import json
from research_receipt_v67 import record
from research_budget_v65 import Review
def current(p,heads,review):
 if type(p) is not dict or p.get('kind')!='research_proposal' or set(p)!={'kind','digest','question','authority','requires_owner_approval','max_external_calls'}:return None
 if type(p['digest']) is not str or p['digest'] not in heads:return None
 return record({k:v for k,v in p.items() if k!='kind'},review)
def main():
 r=Review(2);p=dict(kind='research_proposal',digest='a'*64,question='Which evidence is missing?',authority=False,requires_owner_approval=True,max_external_calls=0)
 assert current(p,{'b'*64},r) is None
 assert current(p,{'a'*64},r);assert current(p,{'a'*64},r) is None
 assert current(dict(p,authority=True),{'a'*64},r) is None
 assert current(dict(p,question='Which reports disagree?'),{'a'*64},r)
 assert current(dict(p,question='What is missing?'),{'a'*64},r) is None
 print(json.dumps(dict(protocol='ethos-v68',accepted=2,denied=4,external_calls=0,authority=False)))
if __name__=='__main__':main()
