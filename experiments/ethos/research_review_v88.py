"""V88 joint withdrawal and reversal bounds, with explicit conflict status."""
import json,tempfile,pathlib,itertools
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
 # Reversal bound also covers withdrawal and mixed adversarial edits.
 return dict(head=g['head'],margin=margin,bounds=[lo,hi],conflicted=0 in votes,stable=(lo>0 or hi<0) and 0 not in votes,review_required=True,authority=False)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c in [('A','supported'),('B','supported'),('C','supported'),('D','disputed')]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=[],claim=c))
  for k in range(5):
   a=review(rows,p,k);truth=[]
   votes=[1,1,1,-1]
   for z in itertools.product([-1,0,1],repeat=4):
    if sum(x!=y for x,y in zip(z,votes))<=k:truth.append(sum(z))
   assert a['bounds']==[min(truth),max(truth)] and a['review_required'] and not a['authority']
  assert review(rows[::-1],p)==review(rows,p)
  (p/'A').write_bytes(b'x');assert review(rows,p) is None
 print(json.dumps(dict(protocol='ethos-v88-joint-bounds',exhaustive=True,authority=False)))
