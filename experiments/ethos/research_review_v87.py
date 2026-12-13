"""V87 worst-case claim reversal as well as withdrawal; bounded review heuristic."""
import json,pathlib,tempfile
from research_review_v83 import groups
from research_review_v82 import digest
def review(rows,root,k=1):
 if type(k) is not int or not 0<=k<=4:return None
 g=groups(rows,root)
 if g is None:return None
 by={r['id']:r for r in rows};votes=[]
 for group in g['groups']:
  claims={by[x]['claim'] for x in group};votes.append(0 if len(claims)>1 else 1 if claims=={'supported'} else -1)
 margin=sum(votes);lo=margin-sum(sorted([v+1 for v in votes],reverse=True)[:k]);hi=margin+sum(sorted([1-v for v in votes],reverse=True)[:k])
 return dict(head=g['head'],margin=margin,reversal_bounds=[lo,hi],k=k,stable=lo>0 or hi<0,review_required=True,authority=False)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,claim in [('A','supported'),('B','supported'),('C','supported'),('D','disputed')]:
   b=n.encode();(p/n).write_bytes(b);rows.append(dict(id=n,sha256=digest(b),parents=[],claim=claim))
  assert review(rows,p,1)['reversal_bounds']==[0,4] and not review(rows,p,1)['stable'];assert review(rows,p,0)['stable'];assert review(rows,p,5) is None;assert review(rows[::-1],p)==review(rows,p)
  (p/'A').write_bytes(b'changed');assert review(rows,p) is None
  print(json.dumps(dict(protocol='ethos-v87-reversal',fragile_detected=True,tamper_denied=True,authority=False)))
