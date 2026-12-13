"""V94: canonical review receipt; hash is integrity, not authority."""
from research_review_v93 import envelope,verify
from research_review_v82 import digest
import json,tempfile,pathlib,hashlib
def checksum(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def receipt(rows,root,k=4):
 e=envelope(rows,root,k)
 return None if e is None else dict(envelope=e,sha256=checksum(e),authority=False)
def verify_receipt(r,rows,root):
 try:return type(r) is dict and set(r)=={'envelope','sha256','authority'} and r['authority'] is False and r['sha256']==checksum(r['envelope']) and verify(r['envelope'],rows,root)
 except (ValueError,TypeError,KeyError):return False
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  r=receipt(rows,p);assert verify_receipt(r,rows[::-1],p);assert not verify_receipt(dict(r,sha256='0'*64),rows,p);r['envelope']['authority']=True;r['sha256']=checksum(r['envelope']);assert not verify_receipt(r,rows,p)
 print(json.dumps(dict(protocol='ethos-v94-review-receipt',passed=True,authority=False)))
