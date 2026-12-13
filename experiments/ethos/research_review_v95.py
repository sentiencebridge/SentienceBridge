"""V95 verify a bounded batch of receipts, rejecting duplicates and tampering."""
from research_review_v94 import receipt,verify_receipt
from research_review_v82 import digest
import json,tempfile,pathlib
def verify_batch(items,rows,root):
 if not isinstance(items,list) or not 1<=len(items)<=4:return False
 if not all(verify_receipt(r,rows,root) for r in items):return False
 return len({r['sha256'] for r in items})==len(items)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  r=receipt(rows,p);assert verify_batch([r],rows[::-1],p);assert not verify_batch([r,r],rows,p);assert not verify_batch([],rows,p);assert not verify_batch([dict(r,sha256='0'*64)],rows,p)
 print(json.dumps(dict(protocol='ethos-v95-bounded-batch',passed=True,authority=False)))
