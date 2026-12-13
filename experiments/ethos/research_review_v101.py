"""V98: append-only review history with externally pinned head. Never grants authority."""
import re
from research_review_v97 import context_pin,verify_context,receipt,digest,checksum
import json,tempfile,pathlib
def link(items,context,previous):
 pin=context_pin(items,context)
 if pin is None or type(previous) is not str or not re.fullmatch('[0-9a-f]{64}',previous):return None
 return dict(context=context,previous=previous,pin=pin,head=checksum(dict(previous=previous,pin=pin,authority=False)),authority=False)
def verify_chain(history,expected,expected_contexts=None):
 if type(expected) is not str or not re.fullmatch('[0-9a-f]{64}',expected) or type(history) is not list or not 1<=len(history)<=8:return False
 prior='0'*64;seen=set()
 try:
  for row in history:
   items,context,rows,root,record=row
   if type(context) is not str or context in seen:return False
   seen.add(context)
   fresh=link(items,context,prior)
   if fresh is None or type(record) is not dict or json.dumps(fresh,sort_keys=True)!=json.dumps(record,sort_keys=True) or not verify_context(items,record['pin'],context,rows,root):return False
   prior=record['head']
  return prior==expected and (expected_contexts is None or (type(expected_contexts) is list and expected_contexts==[row[1] for row in history]))
 except (TypeError,ValueError,KeyError):return False
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  a=receipt(rows,p);r1=link([a],'review-A','0'*64);r2=link([a],'review-B',r1['head']);history=[([a],'review-A',rows,p,r1),([a],'review-B',rows,p,r2)];assert verify_chain(history,r2['head'],['review-A','review-B']);assert not verify_chain(history,r2['head'],['review-B','review-A']);assert not verify_chain(history[::-1],r2['head']);assert not verify_chain(history[:1],r2['head']);assert not verify_chain(history,'0'*64);assert link([a],'review-A','z'*64) is None;repeat=link([a],'review-A',r1['head']);assert not verify_chain([history[0],([a],'review-A',rows,p,repeat)],repeat['head']);assert not verify_chain([(*history[0][:-1],dict(r1,authority=0)),history[1]],r2['head'])
 print(json.dumps(dict(protocol='ethos-v101-ordered-context-pin',passed=True,authority=False)))
