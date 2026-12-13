"""V119: composition-aware lexical intent and independent rejection head.
V118 evaluated failures become development supervision. Fresh tests stay separate.
The original decoder is read-only; no pretrained model, dictionary, or external actions.
"""
import sys,json,pathlib,zlib,torch
from torch import nn
from torch.nn import functional as F
from collections import Counter
import subword_intent_v118 as old
from semantic_intent_v117 import Semantic,decoder_hash,FRESH,FRESH_PAIRS,examples
from multitask_language_v115b import generate,features,answer,SLOTS
from frozen_lexical_v116 import digest
D=1536
HARD={
'compare':['compare the status of {a} with the status of {b}','compare the evidence for {a} against {b}','how does the condition of {a} compare with {b}','differentiate the state of {a} from {b}'],
'status':['give me a synopsis of {a}','describe the condition of {a}','report on {a} alone','summarize the disposition of {a}'],
'research':['audit the evidence for {a}','probe what information is missing for {a}','ascertain the requirements for {a}','examine what evidence is required for {a}'],
'reject':['tell me the status of both {a} and {b}','report the condition of {a} and {b}','give me evidence for {a} and {b}','investigate both {a} and {b}','compare {a} with {b} and report their status','do not investigate {a}','do not describe {a}','report the status of {a} or compare it with {b}','tell me the evidence and status of {a}','do not contrast {a} against {b}']}
DEV={
'compare':['contrast the condition of {a} with {b}','compare the standing of {a} against {b}'],
'status':['give me an update about {a}','describe the current disposition of {a}'],
'research':['probe the evidence for {a}','audit what is missing for {a}'],
'reject':['give me the status of {a} as well as {b}','do not check evidence for {a}','compare {a} and {b} then investigate {b}','report both the evidence and status for {a}','what is happening']}
FRESH_TEST={
'compare':['compare the conditions of {a} and {b}','contrast the status of {a} against {b}','differentiate the evidence of {a} from {b}','how does the state of {a} compare to {b}'],
'status':['summarize the current standing of {a}','give me a disposition report for {a}','describe the present condition of {a}','what is the state of {a} today'],
'research':['audit the documentation for {a}','probe the information needed for {a}','ascertain what evidence to check for {a}','investigate the missing documentation for {a}'],
'reject':['give me the conditions of both {a} and {b}','summarize {a} and {b} status','what documentation is needed for both {a} and {b}','describe {a} and investigate {a}','do not give me a status update for {a}','please do not compare {a} with {b}','compare {a} with {b} then report {a} status','tell me about both {a} and {b}','what are the weather conditions']}
ROOTS={
'compare':['contrast {a} vis a vis {b}','rank {a} relative to {b}'],
'status':['provide a briefing on {a}','describe the circumstances surrounding {a}'],
'research':['scrutinize the evidence for {a}','determine what documentation is needed for {a}'],
'reject':['translate both {a} and {b}','do not rank {a} against {b}','summarize the plot of a film']}
def normalize(s):return ' '.join(old.tokens(s))
def dataset(*sources):
 out={}
 for source in sources:
  for q,l in old.forms(source).items():
   q=normalize(q)
   if q in out:assert out[q]==l,(q,l,out[q])
   out[q]=l
 return out
def vec(q):
 ts=old.tokens(q);v=torch.zeros(D+2);ws=['ENTITY' if t in SLOTS else t for t in ts]
 def add(s):v[zlib.crc32(s.encode())%D]+=1
 for w in ws:
  w='^'+w+'$'
  for n in (2,3,4):
   for j in range(len(w)-n+1):add('c'+w[j:j+n])
 seq=['^']+ws+['$']
 for n in (1,2,3):
  for j in range(len(seq)-n+1):add('w'+' '.join(seq[j:j+n]))
 v[:D]/=max(1.,float(v[:D].norm()))
 for i,a in enumerate(SLOTS):v[D+i]=(ts.index(a)+1)/(len(ts)+1) if a in ts else 1.
 return v
class Compositional(nn.Module):
 def __init__(self):
  super().__init__();self.shared=nn.Sequential(nn.Linear(D,80),nn.Tanh());self.intent=nn.Linear(80,4);self.scope=nn.Linear(80,2);self.order=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,2))
 def forward(self,x):
  h=self.shared(x[:,:D]);return self.intent(h),self.scope(h),self.order(x[:,D:])
@torch.no_grad()
def predict(m,q,t):
 ts=old.tokens(q);i,s,a=m(vec(q)[None]);p=i.softmax(-1)[0];g=s.softmax(-1)[0];k=int(p.argmax());b=int(a.argmax());confidence=min(float(p[k]),float(g[0]))
 count=sum(ts.count(e) for e in SLOTS);distinct=sum(e in ts for e in SLOTS)
 if k==3 or int(g.argmax())!=0 or confidence<t or count!=(2 if k==0 else 1) or distinct!=count:return 3,b,confidence
 return k,b,confidence
def evaluate(m,decoder,data,t,baseline=False,decode=True):
 c=Counter();errors=[]
 for q,(y,a) in data.items():
  k,b,p=old.predict(m,q,t) if baseline else predict(m,q,t)
  c['questions']+=1;c['correct']+=int(k==y and (y==3 or b==a));c['in_scope']+=int(y!=3);c['in_scope_correct']+=int(y!=3 and k==y and b==a);c['reject_total']+=int(y==3);c['reject_correct']+=int(y==3 and k==3);c['accepted']+=int(k!=3);c['accepted_wrong']+=int(k!=3 and (k!=y or b!=a))
  if k!=y or (y!=3 and b!=a):errors.append(dict(q=q,expected=old.LABELS[y],actual=old.LABELS[k],confidence=round(p,4)))
  if decode and y!=3 and k!=3:
   for x,z in [(-103,81),(7,7),(66,65)]:
    for u in range(3):
     for v in range(3):
      mask=(u,v);c['responses']+=1;c['responses_exact']+=int(old.decode(decoder,k,b,features(x,z,mask))==answer(old.LABELS[y],x,z,mask,a,1-a))
 return dict(c),errors
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 train=dataset(old.TRAIN,old.FORMS,old.NEW,old.FRESH_FORM,old.FRESH_ROOT,HARD)
 dev=dataset(DEV);fresh=dataset(FRESH_TEST);roots=dataset(ROOTS)
 assert not set(train)&(set(dev)|set(fresh)|set(roots));assert not set(dev)&(set(fresh)|set(roots));assert not set(fresh)&set(roots)
 x=torch.stack([vec(q) for q in train]);y=torch.tensor(list(train.values()))
 p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+119);src=next(pathlib.Path(root).rglob(f'v118-{seed}.pt'));before=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True)
  decoder=Semantic();decoder.load_state_dict(ck['decoder_state']);decoder.eval();dh=decoder_hash(decoder);assert dh==ck['decoder_sha256']
  b=old.Lexical();b.load_state_dict(ck['state_dict']);b.eval()
  m=Compositional();opt=torch.optim.AdamW(m.parameters(),lr=.008);mask=y[:,0]!=3
  for _ in range(550):
   i,s,a=m(x);loss=F.cross_entropy(i,y[:,0])+F.cross_entropy(s,(~mask).long())+F.cross_entropy(a[mask],y[mask,1]);opt.zero_grad();loss.backward();opt.step()
  m.eval()
  candidates=[.5,.65,.8,.9,.95,.98]
  scores=[(t,evaluate(m,decoder,dev,t,decode=False)[0]) for t in candidates]
  t=max(scores,key=lambda z:(-z[1]['accepted_wrong'],z[1]['correct'],z[0]))[0]
  f,fe=evaluate(m,decoder,fresh,t);r,re=evaluate(m,decoder,roots,t)
  fb,_=evaluate(b,decoder,fresh,ck['threshold'],True,False);rb,_=evaluate(b,decoder,roots,ck['threshold'],True,False)
  seen,errs=evaluate(m,decoder,dataset(old.FRESH_FORM,old.FRESH_ROOT),t,decode=False)
  retained=sum(generate(decoder,q,n)==y for _,_,q,n,y in examples(FRESH,FRESH_PAIRS));assert retained==1296
  assert before==digest(src) and dh==decoder_hash(decoder)
  print(json.dumps(dict(protocol='genesis-v119-compositional',seed=seed,training=len(train),threshold=t,development=scores,fresh=f,baseline=fb,roots=r,roots_baseline=rb,prior_v118_development=seen,prior_errors=errs,fresh_errors=fe,root_errors=re,v117_retained=retained,decoder_unchanged=True,authority=False,caveat='Synthetic labeled templates; no independent open-domain guarantee.')),flush=True)
  torch.save(dict(seed=seed,source_sha256=before,decoder_sha256=dh,threshold=t,state_dict=m.state_dict(),decoder_state=decoder.state_dict()),p/f'v119-{seed}.pt')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
