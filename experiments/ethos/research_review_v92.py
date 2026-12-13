"""V92 verify generated conflict explanations against fresh source review."""
from research_review_v91 import explain
from research_review_v82 import digest
import json,tempfile,pathlib
def verify_explanation(candidate,rows,root,k=4):
 fresh=explain(rows,root,k)
 return fresh is not None and type(candidate) is dict and candidate==fresh
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  z=explain(rows,p);assert verify_explanation(z,rows[::-1],p);z['conflicts'][0]['declared_edges']=[];assert not verify_explanation(z,rows,p)
  z=explain(rows,p);(p/'B').write_bytes(b'tamper');assert not verify_explanation(z,rows,p)
 print(json.dumps(dict(protocol='ethos-v92-explanation-reverification',passed=True,authority=False)))
