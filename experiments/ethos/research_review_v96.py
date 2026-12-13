"""V96: verify a review receipt batch against an externally retained canonical digest."""
from research_review_v95 import verify_batch,receipt,digest
from research_review_v94 import checksum
import json,tempfile,pathlib
def batch_digest(items):return checksum(sorted(r['sha256'] for r in items))
def verify_pinned(items,expected,rows,root):
 try:return verify_batch(items,rows,root) and batch_digest(items)==expected
 except (TypeError,ValueError,KeyError):return False
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  a=receipt(rows,p);pin=batch_digest([a]);assert verify_pinned([a],pin,rows[::-1],p);assert not verify_pinned([a],'0'*64,rows,p);(p/'B').write_bytes(b'tamper');assert not verify_pinned([a],pin,rows,p)
 print(json.dumps(dict(protocol='ethos-v96-pinned-batch',passed=True,authority=False)))
