"""Bound review receipt to verified proposal content and owner approval requirement. No execution."""
import hashlib,json
from research_budget_v65 import Review
def record(p,review):
 if type(p) is not dict or set(p)!={'digest','question','authority','requires_owner_approval','max_external_calls'}:return None
 d=p['digest'];q=p['question']
 if type(d) is not str or len(d)!=64 or any(c not in '0123456789abcdef' for c in d) or type(q) is not str or not 1<=len(q)<=160 or not all(c.isascii() and (c.isalnum() or c in ' ?,.-') for c in q):return None
 ident=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if not review.record(dict(id=ident,authority=p['authority'],requires_owner_approval=p['requires_owner_approval'],max_external_calls=p['max_external_calls'])):return None
 return dict(digest=ident,evidence_digest=d,authority=False,external_calls=0)
def main():
 r=Review(2);p=dict(digest='a'*64,question='Which evidence is missing?',authority=False,requires_owner_approval=True,max_external_calls=0)
 a=record(p,r);assert a and a['external_calls']==0;assert record(p,r) is None;assert record(dict(p,digest='x'*64),r) is None;assert record(dict(p,max_external_calls=1),r) is None
 b=record(dict(p,question='Which evidence conflicts?'),r);assert b and a['digest']!=b['digest'];assert record(dict(p,digest='b'*64),r) is None
 print(json.dumps(dict(protocol='ethos-v67',accepted=2,denied=4,external_calls=0,authority=False)))
if __name__=='__main__':main()
