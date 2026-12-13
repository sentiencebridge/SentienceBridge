"""V118: subword question encoder, explicit reject class, frozen V117 decoder.
Synthetic supervision; unseen word forms and unseen roots reported separately.
No pretrained language model, no runtime synonym dictionary.
"""
import re,zlib,sys,json,hashlib,pathlib,torch
from torch import nn
from torch.nn import functional as F
from collections import Counter
from semantic_intent_v117 import Semantic,decoder_hash,FRESH,FRESH_PAIRS,FORMS,NEW,PAIRS,texts,examples
from multitask_language_v115b import VOC,SLOTS,features,answer,generate,B,E,rows
from frozen_lexical_v116 import digest
D=768
LABELS=list(FORMS)+['reject']
TRAIN={
'compare':['compare {a} with {b}','contrast {a} against {b}','comparison of {a} and {b}','evaluate {a} versus {b}','assess {a} relative to {b}','weigh {a} against {b}','tell me the difference between {a} and {b}','which is greater {a} or {b}'],
'status':['report the status of {a}','give me the condition of {a}','describe the state of {a}','what is the situation with {a}','update me on {a}','tell me the current standing of {a}','summarize the status of {a}'],
'research':['what evidence should i check for {a}','investigate {a}','what information is required for {a}','verify the evidence for {a}','what should i examine for {a}','research what is missing for {a}','what documentation is needed for {a}'],
'reject':['hello there','tell me a story','what is the weather','compare {a}','report {a} and {b} status','compare {a} and {b} and verify {a}','what about {a}','status or evidence for {a}','do not compare {a} and {b}','what is the meaning of life','where is {a}','what is the status of']}
DEV={
'compare':['comparing {a} against {b}','evaluate the difference between {a} and {b}'],
'status':['give me a status update for {a}','what is the present condition of {a}'],
'research':['investigate the evidence for {a}','what information should i verify for {a}'],
'reject':['compare or investigate {a} and {b}','tell me about {a}','compare','tell me the weather today']}
FRESH_FORM={
'compare':['COMPARISONS: {a} versus {b}!','Contrasting {a} with {b}?','Evaluating {a} against {b}.'],
'status':['Status updates for {a}?','Describe {a} conditions.','Reporting the state of {a}!'],
'research':['Investigating {a}?','What verifications are needed for {a}?','Examine the documentation for {a}.'],
'reject':['compare {a} and {b} or investigate {a}?','Do not report the status of {a}.','What about the weather?','Compare {a} with {a}.','Tell me the status of both {a} and {b}.','What is {a}?']}
FRESH_ROOT={
'compare':['juxtapose {a} with {b}','distinguish {a} from {b}','differentiate {a} and {b}'],
'status':['what is the disposition of {a}','give me the circumstances of {a}','provide a synopsis of {a}'],
'research':['probe {a}','audit {a}','ascertain the requirements for {a}'],
'reject':['sing a song about {a}','translate {a} into french','invent a story about {a}','why is the sky blue']}
def tokens(s):return re.findall(r"[a-z0-9]+",s.lower())
def vector(s):
 ts=tokens(s);v=torch.zeros(D+2)
 for word in ts:
  w='^'+word+'$'
  for n in (2,3,4):
   for i in range(len(w)-n+1):v[zlib.crc32(w[i:i+n].encode())%D]+=1
 v[:D]/=max(1.,float(v[:D].norm()))
 for i,a in enumerate(SLOTS):v[D+i]=(ts.index(a)+1)/(len(ts)+1) if a in ts else 1.
 return v
def forms(d):
 out={}
 for k,fs in d.items():
  for f in fs:
   for a in range(2):
    q=f.format(a=SLOTS[a],b=SLOTS[1-a])
    label=(LABELS.index(k),a if k!='reject' else 0)
    if q in out:assert out[q]==label
    out[q]=label
 return out
class Lexical(nn.Module):
 def __init__(self):
  super().__init__();self.intent=nn.Sequential(nn.Linear(D,64),nn.Tanh(),nn.Linear(64,4));self.order=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,2))
 def forward(self,x):return self.intent(x[:,:D]),self.order(x[:,D:])
@torch.no_grad()
def decode(m,i,a,n):
 h=m.enc(torch.tensor([[float(i==j) for j in range(3)]+[float(a==j) for j in range(2)]+n])).unsqueeze(0)
 t=torch.tensor([[B]]);o=[]
 for _ in range(12):
  z,h=m.gru(m.emb(t),h);t=m.out(z).argmax(-1);k=int(t.item());o.append(k)
  if k==E:break
 return o
@torch.no_grad()
def predict(m,q,threshold):
 ts=tokens(q);i,a=m(vector(q).unsqueeze(0));p=i.softmax(-1)[0];k=int(p.argmax());order=int(a.argmax())
 # Structural gate has no lexical intent dictionary; rejects impossible entity counts.
 count=sum(ts.count(s) for s in SLOTS);distinct=sum(s in ts for s in SLOTS)
 if k==3 or float(p[k])<threshold or count!=(2 if k==0 else 1) or distinct!=count:return 3,order,float(p[k])
 return k,order,float(p[k])
def assess(m,decoder,data,threshold):
 c=Counter();errors=[]
 for q,(y,a) in data.items():
  k,b,conf=predict(m,q,threshold);c['questions']+=1;c['correct']+=int(k==y and (y==3 or a==b));c['accepted']+=int(k!=3);c['reject_total']+=int(y==3);c['reject_correct']+=int(y==3 and k==3);c['in_scope']+=int(y!=3);c['in_scope_correct']+=int(y!=3 and k==y and a==b)
  if k!=3:c['accepted_wrong']+=int(k!=y or a!=b)
  if y!=3 and k!=3:
   for x,z in [(-81,72),(5,5),(44,43)]:
    for u in range(3):
     for v in range(3):
      mask=(u,v);c['responses']+=1;c['responses_exact']+=int(decode(decoder,k,b,features(x,z,mask))==answer(LABELS[y],x,z,mask,a,1-a))
  if k!=y or (y!=3 and a!=b):errors.append(dict(q=q,expected=LABELS[y],actual=LABELS[k],confidence=round(conf,3)))
 return dict(c),errors
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 train=forms(TRAIN);train.update(forms(FORMS));train.update(forms(NEW));dev=forms(DEV);fresh=forms(FRESH_FORM);roots=forms(FRESH_ROOT)
 # V117's previous fresh evaluation is a separate retained benchmark, not training data here.
 assert not set(train)&set(dev) and not set(train)&set(fresh) and not set(train)&set(roots)
 assert not set(dev)&set(fresh) and not set(dev)&set(roots)
 known={t for q in train for t in tokens(q)}
 p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 x=torch.stack([vector(q) for q in train]);y=torch.tensor(list(train.values()))
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+118);src=next(pathlib.Path(root).rglob(f'v117-{seed}.pt'));before=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True)
  decoder=Semantic();decoder.load_state_dict(ck['state_dict']);decoder.eval()
  dh=decoder_hash(decoder);assert dh==ck['decoder_sha256']
  m=Lexical();opt=torch.optim.AdamW(m.parameters(),lr=.008)
  for _ in range(500):
   i,a=m(x);mask=y[:,0]!=3;loss=F.cross_entropy(i,y[:,0])+F.cross_entropy(a[mask],y[mask,1]);opt.zero_grad();loss.backward();opt.step()
  m.eval()
  candidates=[.5,.65,.8,.9,.95]
  results=[(t,assess(m,decoder,dev,t)[0]) for t in candidates]
  # Fixed dev-only selection; maximize correct decisions then conservative tie-break.
  threshold=max(results,key=lambda z:(z[1]['correct'],-z[1].get('accepted_wrong',0),z[0]))[0]
  f,fe=assess(m,decoder,fresh,threshold);r,re=assess(m,decoder,roots,threshold)
  retention=sum(generate(decoder,q,n)==y for _,_,q,n,y in examples(FRESH,FRESH_PAIRS));assert retention==1296
  assert before==digest(src) and dh==decoder_hash(decoder)
  print(json.dumps(dict(protocol='genesis-v118-subwords',seed=seed,training_questions=len(train),training_words=len(known),threshold=threshold,development=results,fresh_forms=f,fresh_roots=r,unseen_words=sorted({t for q in roots for t in tokens(q)}-known),form_errors=fe,root_errors=re,v117_retained=retention,decoder_unchanged=True,authority=False,caveat='Synthetic small template families; no open-domain or calibrated statistical guarantee.')),flush=True)
  torch.save(dict(seed=seed,source_sha256=before,decoder_sha256=dh,threshold=threshold,state_dict=m.state_dict(),decoder_state=decoder.state_dict()),p/f'v118-{seed}.pt')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
