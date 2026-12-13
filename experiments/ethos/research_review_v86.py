"""V86 worst-case removal of up to k dependency groups, no probabilistic truth claim."""
import json,pathlib,tempfile
from research_review_v83 import groups
from research_review_v82 import digest
def review(rows,root,k=2):
 if type(k) is not int or not 0<=k<=4:return None
 g=groups(rows,root)
 if g is None:return None
 by={r['id']:r for r in rows};votes=[]
 for group in g['groups']:
  claims={by[x]['claim'] for x in group};votes.append(0 if len(claims)>1 else 1 if claims=={'supported'} else -1)
 margin=sum(votes);lo=margin-min(k,votes.count(1));hi=margin+min(k,votes.count(-1))
 return dict(head=g['head'],margin=margin,bounds=[lo,hi],k=k,stable=lo>0 or hi<0,review_required=True,authority=False)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,claim in [('A','supported'),('B','supported'),('C','supported'),('D','disputed')]:
   b=n.encode();(p/n).write_bytes(b);rows.append(dict(id=n,sha256=digest(b),parents=[],claim=claim))
  assert review(rows,p,1)['stable'] and not review(rows,p,2)['stable'];assert review(rows,p,2)['bounds']==[0,3];assert review(rows,p,5) is None
  assert review(rows[::-1],p)==review(rows,p);(p/'A').write_bytes(b'changed');assert review(rows,p) is None
  print(json.dumps(dict(protocol='ethos-v86-multi-group',one_group_stable=True,two_group_fragile=True,tamper_denied=True,authority=False)))
