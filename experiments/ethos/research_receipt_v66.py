"""Local review receipt binds proposal identity and content, never authorizes calls."""
import json,hashlib
from research_budget_v65 import Review
def receipt(p,review):
 if not review.record(p):return None
 return dict(digest=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest(),authority=False,external_calls=0)
def main():
 r=Review(2);p=dict(id='a',authority=False,requires_owner_approval=True,max_external_calls=0);a=receipt(p,r);assert a and not a['authority'];assert receipt(p,r) is None;assert receipt(dict(p,id='b',max_external_calls=1),r) is None;b=receipt(dict(p,id='b'),r);assert b and a['digest']!=b['digest'];assert receipt(dict(p,id='c'),r) is None;print(json.dumps(dict(protocol='ethos-v66',accepted=2,denied=3,external_calls=0)))
if __name__=='__main__':main()
