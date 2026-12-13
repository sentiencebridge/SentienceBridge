"""V93: exact bounded review envelope; no authority to act."""
from research_review_v92 import verify_explanation
from research_review_v91 import explain
from research_review_v82 import digest
import json,tempfile,pathlib
def envelope(rows,root,k=4):
 if type(k) is not int or not 0<=k<=4:return None
 e=explain(rows,root,k)
 return None if e is None else dict(version=93,scope='declared evidence only',budget=k,explanation=e,authority=False,review_required=True)
def verify(candidate,rows,root):
 if type(candidate) is not dict:return False
 k=candidate.get('budget')
 fresh=envelope(rows,root,k)
 return fresh is not None and candidate==fresh and verify_explanation(candidate['explanation'],rows,root,k)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  z=envelope(rows,p);assert verify(z,rows[::-1],p)
  assert not verify(dict(z,authority=True),rows,p) and not verify(dict(z,budget=99),rows,p)
  (p/'B').write_bytes(b'tamper');assert not verify(z,rows,p)
 print(json.dumps(dict(protocol='ethos-v93-review-envelope',passed=True,authority=False)))
