"""Externally pinned context sequence is mandatory for this review profile."""
import json,tempfile,pathlib
from research_review_v101 import verify_chain,link
from research_review_v97 import receipt,digest
def verify_ordered(history,head,contexts):
 if type(contexts) is not list or not 1<=len(contexts)<=8 or any(type(c) is not str or not c or len(c)>128 for c in contexts) or len(set(contexts))!=len(contexts):return False
 return verify_chain(history,head,contexts)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);(p/'A').write_bytes(b'A');rows=[dict(id='A',sha256=digest(b'A'),parents=[],claim='supported')]
  a=receipt(rows,p);r=link([a],'review-A','0'*64);h=[([a],'review-A',rows,p,r)]
  assert verify_ordered(h,r['head'],['review-A'])
  for bad in (None,[],['review-B'],['review-A','review-A'],[1],'review-A'):
   assert not verify_ordered(h,r['head'],bad)
  assert not verify_ordered(h,'0'*64,['review-A'])
 print(json.dumps(dict(protocol='ethos-v102-mandatory-context-pin',passed=True,authority=False)))
