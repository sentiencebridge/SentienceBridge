"""Reload verified V113 weights and evaluate fresh values, no retraining."""
import hashlib,json,sys,torch
from pathlib import Path
import grounded_mixed_v113 as m
HASHES={9701:'62f020e9cb570c5b117c0d22cbcdbbac50785b3470a93a921760de37909af99d',9702:'ef28ac1c402323e7f910f131cdc28ffba5bb9acbde5d5c41cd5a3f3fd4f84b20',9703:'8e82c85f73312c58f8eafa5cf6df7eeff6ee808925da8a60f27f141e1733e5c5'}
def load(root,seed):
 p=Path(root)/f'v113-seed-{seed}.pt';assert hashlib.sha256(p.read_bytes()).hexdigest()==HASHES[seed]
 obj=torch.load(p,map_location='cpu',weights_only=True);assert obj['seed']==seed and obj['vocab']==m.VOC
 model=m.Model();model.load_state_dict(obj['state_dict'],strict=True);return model.eval()
def cases():
 pairs=[(a,b) for a in [-101,-33,17,89,204] for b in [-101,-33,17,89,204]]+[(x,x+d) for x in [-101,204] for d in [-3,-1,1,3]]
 for x,y in pairs:
  for a,b in [(0,1),(1,0)]:
   for i in range(3):
    for j in range(3):
     for f in m.FORMS:
      q=f.format(a=m.NAMES[a],b=m.NAMES[b]);yield m.enc(q),m.features(x,y,(i,j)),m.answer(x,y,(i,j),a,b),(x,y,i,j,q)
def main(root):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 for seed in HASHES:
  model=load(root,seed);old=list(m.rows(True));new=list(cases());errors=[]
  for q,n,y,meta in new:
   g=m.gen(model,q,n)
   if g!=y:errors.append([meta,[m.VOC[k] for k in g],[m.VOC[k] for k in y]])
  retained=sum(m.gen(model,q,n)==y for q,n,y,_ in old)
  print(json.dumps(dict(protocol='genesis-v114-frozen',seed=seed,hash_verified=True,retained=retained,retained_total=len(old),fresh=len(new),exact=len(new)-len(errors),errors=errors[:5],authority=False,caveat='Frozen synthetic model; new numerical values, same bounded grammar.')),flush=True)
  assert retained==len(old) and not errors
if __name__=='__main__':main(sys.argv[1])
