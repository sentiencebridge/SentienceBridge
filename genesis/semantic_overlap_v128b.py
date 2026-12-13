"""V128 overlapping auxiliary contexts with held-out task words and contrastive anchor constraints."""
import sys,json,pathlib,torch,re
from torch import nn
from torch.nn import functional as F
import semantic_v126 as v
from frozen_lexical_v116 import digest
from raw_memory_v122b import Encoder
from entity_attention_v125 import Attention,Memory,Response
GROUPS=[['ready','prepared','available','set','equipped','primed'],['blocked','stalled','obstructed','halted','impeded','jammed'],['pending','waiting','awaiting','unresolved','queued','outstanding'],['complete','finished','done','concluded','ended','resolved']]
WORDS=sorted(w for g in GROUPS for w in g)
SHARED=['the task status is','the work remains in this condition','the team reports the current situation','we can discuss the progress']
SPEC=[['can begin','resources present','able proceed'],['barrier prevents','cannot proceed','work stopped'],['not yet decided','answer later','still queue'],['all work ended','nothing remains','task over']]
def fit(seed,contrast):
 torch.manual_seed(seed);ctx=sorted(set(w for s in SHARED+sum(SPEC,[]) for w in s.split()));rows=[]
 for k,g in enumerate(GROUPS):
  for w in g:
   for phrase in SHARED*3+SPEC[k]+SPEC[(k+1)%4][:1]:
    rows.extend((WORDS.index(w),ctx.index(t)) for t in phrase.split())
 x,y=torch.tensor(rows).T;emb=nn.Embedding(len(WORDS),24);head=nn.Linear(24,len(ctx));opt=torch.optim.AdamW([*emb.parameters(),*head.parameters()],lr=.03)
 anchor=torch.tensor([WORDS.index(w) for g in GROUPS for w in g[:2]]);labels=torch.arange(4).repeat_interleave(2)
 for _ in range(450):
  loss=F.cross_entropy(head(emb(x)),y)
  if contrast:
   z=F.normalize(emb(anchor),dim=-1);sim=z@z.T;mask=~torch.eye(len(anchor),dtype=torch.bool);same=labels[:,None]==labels[None,:];loss=loss+.25*((1-sim)[mask&same].mean()+F.relu(sim[~same]-.15).mean())
  opt.zero_grad();loss.backward();opt.step()
 return emb.eval(),head.eval()
@torch.no_grad()
def mapping(m,method):
 emb,head=m
 z=F.normalize(emb.weight,dim=-1) if method=='cosine' else F.normalize(head(emb.weight).softmax(-1).sqrt(),dim=-1)
 a=z[[WORDS.index(g[0]) for g in GROUPS]];s=z@a.T
 return {w:GROUPS[int(s[i].argmax())][0] for i,w in enumerate(WORDS)}
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);original=v.parse;v.SYN=GROUPS;gold={w:g[0] for g in GROUPS for w in g};held=[w for g in GROUPS for w in g[2:]]
 for seed in (11501,11502,11503):
  src=next(pathlib.Path(root).rglob(f'v127-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True);enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();att=Attention();att.load_state_dict(ck['attention']);att.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval();dec=Response();dec.load_state_dict(ck['response']);dec.eval()
  scores={}
  for mode in ('cosine','distribution','dictionary'):
   m=fit(seed,False) if mode!='dictionary' else None;mp=mapping(m,mode) if m else gold
   def parse(model,q):
    ts=re.findall('[a-z0-9]+',q.lower())
    if sum(w in mp for w in ts)>1:return None
    return original(model,' '.join(mp.get(w,w) for w in ts))
   v.parse=parse;scores[mode]=dict(heldout=sum(mp[w]==gold[w] for w in held),total=len(held),dialogue=v.evaluate(enc,att,mem,dec,seed+528000))
   if mode=='distribution':torch.save(dict(embedding=m[0].state_dict(),context_head=m[1].state_dict(),words=WORDS,source_sha256=h,encoder=ck['encoder'],attention=ck['attention'],memory=ck['memory'],response=ck['response']),p/f'v128b-{seed}.pt')
  assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v128b-context-distribution',seed=seed,scores=scores,authority=False,caveat='Curated auxiliary contexts include all 24 words; compare same trained embeddings using latent cosine vs predicted context-distribution affinity; dialogue uses final synonym per group. No open-domain claims.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
