"""Controlled oracle-retrieval baseline. Not Eden or a consciousness test."""
import json,pathlib,sys,torch
from generative_v147 import LM,words,NAMES,PLACES
def main(root):
 torch.set_num_threads(2)
 for seed in (14701,14702):
  ck=torch.load(next(pathlib.Path(root).rglob(f'g3-{seed}.pt')),weights_only=True)
  vocab=ck['vocab'];ix={w:i for i,w in enumerate(vocab)};m=LM(len(vocab),ck['dim'],ck['context']);m.load_state_dict(ck['state']);m.eval()
  @torch.no_grad()
  def answer(q):
   ids=[2]+[ix.get(w,1) for w in words(q)]+[3];out=[]
   for _ in range(24):
    logits=m(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');t=int(logits.argmax())
    if t==4:break
    out.append(vocab[t]);ids.append(t)
   return out
  stats={k:dict(n=0,correct=0,wrong_old=0,other=0) for k in ('full','oracle','stale','none')}
  for i,n in enumerate(NAMES):
   for j,old in enumerate(PLACES):
    new=PLACES[(j+5+i%3)%len(PLACES)]
    question=f'where is {n} now?'
    prompts={'full':f'{n} was at the {old}. then {n} went to the {new}. '+question,
    'oracle':f'{n} was at the {new}. '+question,'stale':f'{n} was at the {old}. '+question,'none':question}
    for k,q in prompts.items():
     out=answer(q);valid=[words(f'{n} is now at the {p}.') for p in PLACES]+[words(f'{n} is at the {p}.') for p in PLACES]
     s=stats[k];s['n']+=1
     if out in (words(f'{n} is now at the {new}.'),words(f'{n} is at the {new}.')):s['correct']+=1
     elif out in (words(f'{n} is now at the {old}.'),words(f'{n} is at the {old}.')):s['wrong_old']+=1
     else:s['other']+=1
  print(json.dumps(dict(protocol='genesis-g3-oracle-retrieval-ablation',seed=seed,conditions=stats,authority=False,caveat='Oracle uses fixture truth, not a learned Eden retriever; exact canonical answer scoring; same questions across conditions.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
