"""V97: pinned batch verification with explicit review context, never grants authority."""
from research_review_v96 import verify_pinned,batch_digest,receipt,digest,checksum
import json,tempfile,pathlib
def context_pin(items,context):
 if type(context) is not str or not 1<=len(context)<=128 or not context.strip():return None
 return checksum(dict(context=context,batch=batch_digest(items),authority=False))
def verify_context(items,expected,context,rows,root):
 try:return type(expected) is str and verify_pinned(items,batch_digest(items),rows,root) and expected==context_pin(items,context)
 except (TypeError,ValueError,KeyError):return False
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  a=receipt(rows,p);pin=context_pin([a],'review-A');assert verify_context([a],pin,'review-A',rows[::-1],p);assert not verify_context([a],pin,'review-B',rows,p);assert not verify_context([a,a],pin,'review-A',rows,p)
 print(json.dumps(dict(protocol='ethos-v97-context-pin',passed=True,authority=False)))
