"""V89: expose sensitivity at every bounded adversarial budget, no authority."""
from research_review_v88 import review
from research_review_v82 import digest
import tempfile,pathlib,json
def profile(rows,root,max_k=4):
 if type(max_k) is not int or not 0<=max_k<=4:return None
 levels=[review(rows,root,k) for k in range(max_k+1)]
 if any(x is None for x in levels) or len({x['head'] for x in levels})!=1:return None
 return dict(head=levels[0]['head'],levels=[dict(k=k,bounds=x['bounds'],stable=x['stable']) for k,x in enumerate(levels)],first_fragile=next((k for k,x in enumerate(levels) if not x['stable']),None),authority=False,review_required=True)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c in [('A','supported'),('B','supported'),('C','supported'),('D','disputed')]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=[],claim=c))
  a=profile(rows,p);assert a['first_fragile']==1 and a==profile(rows[::-1],p)
  assert all(x['bounds'][0]>=y['bounds'][0] and x['bounds'][1]<=y['bounds'][1] for x,y in zip(a['levels'],a['levels'][1:]))
  assert profile(rows,p,5) is None;(p/'B').write_bytes(b'tamper');assert profile(rows,p) is None
 print(json.dumps(dict(protocol='ethos-v89-sensitivity-profile',authority=False,passed=True)))
