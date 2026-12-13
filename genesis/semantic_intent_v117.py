"""V117: learned position-invariant intent and entity-order encoder.
V116 examples are development data, never fresh test data. Decoder is frozen.
"""
import hashlib,json,pathlib,sys,torch
from torch import nn
from torch.nn import functional as F
from collections import Counter
from multitask_language_v115b import Model,VOC,I,P,FORMS,SLOTS,rows,encode,features,answer,generate
from frozen_lexical_v116 import NEW,PAIRS,digest

FRESH={
 'compare':['contrast {a} with {b}','compare {a} against {b}','tell me how {a} and {b} compare','how does {a} contrast against {b}'],
 'status':['tell me {a} status','what is the status for {a}','report the status for {a}','give me {a} status'],
 'research':['which evidence is needed for {a}','what should i verify for {a}','tell me what evidence is needed for {a}','which evidence should i verify for {a}'],
}
FRESH_PAIRS=[(-109,91),(73,72),(72,73),(9,9),(103,-77),(-9,-9)]
def texts(forms):
 for k,fs in forms.items():
  for f in fs:
   for a in range(2):
    yield k,a,f.format(a=SLOTS[a],b=SLOTS[1-a])
def examples(forms,pairs):
 for k,a,q in texts(forms):
  for x,y in pairs:
   for i in range(3):
    for j in range(3):
     yield k,a,encode(q),features(x,y,(i,j)),answer(k,x,y,(i,j),a,1-a)

class Semantic(Model):
 def __init__(self):
  super().__init__()
  self.semantic=nn.Sequential(nn.Linear(len(VOC),32),nn.Tanh(),nn.Linear(32,3))
  self.subject=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,2))
 def classify(self,q):
  # Generic token occurrence features; no hand-coded intent keywords.
  bow=F.one_hot(q,len(VOC)).float().sum(1)
  bow[:,P]=0
  # Entity positions only, with absent entities represented by a sentinel.
  pos=torch.arange(q.shape[1],device=q.device).expand_as(q)
  idx=torch.stack([torch.where(q==I[s],pos,q.shape[1]).amin(1) for s in SLOTS],1).float()/q.shape[1]
  return self.semantic(bow),self.subject(idx)

def decoder_hash(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):
  if k.split('.')[0] in ('emb','enc','gru','out'):
   h.update(k.encode());h.update(bytes(v.detach().contiguous().view(torch.uint8).flatten().tolist()))
 return h.hexdigest()

def score(m,cases):
 d={k:Counter() for k in FORMS}
 with torch.no_grad():
  for k,a,q,n,y in cases:
   i,o=m.classify(torch.tensor([q]))
   correct=int(i.argmax())==list(FORMS).index(k)
   order=int(o.argmax())==a
   exact=generate(m,q,n)==y
   c=d[k];c['total']+=1;c['exact']+=int(exact);c['intent']+=int(correct);c['order']+=int(order)
   c['decoder_error_given_correct_intent_order']+=int(correct and order and not exact)
 return {k:dict(v) for k,v in d.items()}
def total(d,key):
 return sum(x.get(key,0) for x in d.values())
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 train=list(texts(FORMS))+list(texts(NEW));fresh=list(texts(FRESH))
 assert not {q for _,_,q in train}&{q for _,_,q in fresh}
 assert len({q for _,_,q in fresh})==len(fresh)
 q=torch.tensor([encode(s) for _,_,s in train]);y=torch.tensor([[list(FORMS).index(k),a] for k,a,_ in train])
 dev=list(examples(NEW,PAIRS));test=list(examples(FRESH,FRESH_PAIRS))
 retained=[(meta[0],int('entitytwo' in meta[1] and ('entityone' not in meta[1] or meta[1].index('entitytwo')<meta[1].index('entityone'))),q,n,y) for q,n,y,meta in rows(True)]
 p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+117);src=pathlib.Path(root)/f'v115b-{seed}.pt';before=digest(src)
  ck=torch.load(src,map_location='cpu',weights_only=True);assert ck['seed']==seed and ck['vocab']==VOC
  old=Model();old.load_state_dict(ck['state_dict']);old.eval()
  base=score(old,test);oldhash=decoder_hash(old)
  m=Semantic();missing=m.load_state_dict(ck['state_dict'],strict=False);assert not missing.unexpected_keys and all(k.startswith(('semantic.','subject.')) for k in missing.missing_keys)
  for name,param in m.named_parameters():param.requires_grad_(name.startswith(('semantic.','subject.')))
  opt=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=.012)
  for _ in range(500):
   i,a=m.classify(q);loss=F.cross_entropy(i,y[:,0])+F.cross_entropy(a,y[:,1]);opt.zero_grad();loss.backward();opt.step()
  m.eval();r=score(m,retained);d=score(m,dev);f=score(m,test)
  same=oldhash==decoder_hash(m) and before==digest(src)
  assert same and total(r,'exact')==594 and total(d,'exact')>=total(score(old,dev),'exact')
  print(json.dumps(dict(protocol='genesis-v117-semantic',seed=seed,training_questions=len(train),fresh_questions=len(fresh),retained=r,v116_development=d,fresh_baseline=base,fresh=f,decoder_unchanged=same,authority=False,caveat='Known vocabulary, synthetic intent labels and explicit entity slots; no open-domain claim.')),flush=True)
  torch.save(dict(seed=seed,vocab=VOC,state_dict=m.state_dict(),source_sha256=before,decoder_sha256=oldhash),p/f'v117-{seed}.pt')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
