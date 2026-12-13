"""V127: small learned distributional word embeddings; held-out words absent from task supervision.
Auxiliary synthetic contexts supply semantic signal; not zero-shot on unseen words."""
import sys,json,pathlib,random,re,torch
from torch import nn
from torch.nn import functional as F
import semantic_v126 as v
from frozen_lexical_v116 import digest
from raw_memory_v122b import Encoder
from entity_attention_v125 import Attention,Memory,Response
WORDS=sorted(w for row in v.SYN for w in row)
# Construct independent auxiliary sentences with contexts shared by synonymous words.
# This is curated synthetic semantic supervision through cooccurrence, not natural corpus discovery.
CONTEXTS=[['can begin now','resources are present','able to proceed'],['cannot proceed','barrier prevents progress','work has stopped'],['not yet resolved','expect an answer later','still in queue'],['all work ended','nothing remains to do','task is over']]
def fit(seed,shuffle=False):
 torch.manual_seed(seed);r=random.Random(seed);ctx=sorted(set(w for row in CONTEXTS for q in row for w in q.split()));rows=[]
 for k,words in enumerate(v.SYN):
  for w in words:
   for phrase in CONTEXTS[(k+1)%4 if shuffle and w==words[-1] else k]:
    for t in phrase.split():rows.append((WORDS.index(w),ctx.index(t)))
 x,y=torch.tensor(rows).T;emb=nn.Embedding(len(WORDS),16);head=nn.Linear(16,len(ctx));opt=torch.optim.AdamW([*emb.parameters(),*head.parameters()],lr=.03)
 for _ in range(350):
  loss=F.cross_entropy(head(emb(x)),y);opt.zero_grad();loss.backward();opt.step()
 return emb.eval()
@torch.no_grad()
def learned_map(emb):
 z=F.normalize(emb.weight,dim=-1);canonical=z[[WORDS.index(row[0]) for row in v.SYN]];# learned context distributions can be more stable than arbitrary latent cosine; score both
 sim=z@canonical.T
 return {w:v.SYN[int(sim[i].argmax())][0] for i,w in enumerate(WORDS)}
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);original=v.parse
 for seed in (11501,11502,11503):
  src=next(pathlib.Path(root).rglob(f'v126-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True);enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();att=Attention();att.load_state_dict(ck['attention']);att.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval();dec=Response();dec.load_state_dict(ck['response']);dec.eval()
  emb=fit(seed);mapping=learned_map(emb);control=learned_map(fit(seed,True));dictionary={w:row[0] for row in v.SYN for w in row}
  def assess(mapping):
   def parse(m,q):
    ts=re.findall('[a-z0-9]+',q.lower())
    if sum(w in mapping for w in ts)>1:return None
    return original(m,' '.join(mapping.get(w,w) for w in ts))
   v.parse=parse
   return v.evaluate(enc,att,mem,dec,seed+327000)
  raw=assess({});learned=assess(mapping);shuffled=assess(control);oracle=assess(dictionary);assert digest(src)==h
  hold=[row[-1] for row in v.SYN];correct=sum(mapping[w]==dictionary[w] for w in hold)
  print(json.dumps(dict(protocol='genesis-v127-distributional',seed=seed,heldout_correct=correct,heldout_total=4,raw=raw,learned=learned,shuffled=shuffled,dictionary=oracle,authority=False,caveat='Curated synthetic auxiliary contexts include held-out status words; task labels exclude them. Four-state task; frozen memory and decoder.')),flush=True)
  torch.save(dict(embedding=emb.state_dict(),words=WORDS,source_sha256=h,encoder=ck['encoder'],attention=ck['attention'],memory=ck['memory'],response=ck['response']),p/f'v127-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
