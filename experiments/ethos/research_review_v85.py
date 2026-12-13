"""V85 evidence review sensitivity to removal of an entire dependency group.
Never turns votes into truth probabilities; no external authority."""
import json,pathlib,tempfile
from research_review_v83 import groups
from research_review_v82 import digest
def review(rows,root):
 g=groups(rows,root)
 if g is None:return None
 by={r['id']:r for r in rows}
 votes=[]
 for group in g['groups']:
  claims={by[k]['claim'] for k in group}
  votes.append(0 if len(claims)>1 else 1 if claims=={'supported'} else -1)
 score=sum(votes);bounds=[min([score]+[score-v for v in votes]),max([score]+[score-v for v in votes])]
 return dict(head=g['head'],groups=len(votes),conflicts=votes.count(0),margin=score,leave_one_group_out=bounds,stable_direction=bool(bounds[0]>0 or bounds[1]<0),review_required=True,authority=False)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for name,claim in [('A','supported'),('B','supported'),('C','disputed')]:
   b=name.encode();(p/name).write_bytes(b);rows.append(dict(id=name,sha256=digest(b),parents=[],claim=claim))
  r=review(rows,p);assert r['margin']==1 and r['leave_one_group_out']==[0,2] and not r['stable_direction']
  (p/'D').write_bytes(b'D');rows.append(dict(id='D',sha256=digest(b'D'),parents=[],claim='supported'));assert review(rows,p)['stable_direction']
  assert review(rows[::-1],p)==review(rows,p);(p/'A').write_bytes(b'tamper');assert review(rows,p) is None
  print(json.dumps(dict(protocol='ethos-v85-sensitivity',fragile_detected=True,stable_detected=True,tamper_denied=True,authority=False,caveat='Heuristic group-removal sensitivity, not calibrated truth probability.')))
