"""V136b: contrastive support classifier diagnostic; no live state mutation."""
import sys,json,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
from composition_v134 import feature,NAMES,ATTR,VALUES,TRAIN,TEST,held
from composition_learning_v136 import NEW,EXTRA,NOVEL,BADTEST
from paraphrase_learning_v135 import AUG,UNSEEN
from frozen_lexical_v116 import digest
NEG_PREFIX=['do not ','never ','please do not ','avoid trying to ','do not attempt to ']
NEG_OTHER=['write a song about {e}','find the weather near {e}','purchase {e}','draw a picture of {e}','remove the entire record','show me a story about {e}','send an email to {e}','what is the price of {e}']
HOLD=[['set the recorded {a} for {e} to {v}','let the {a} of {e} be {v}'],['shift our topic over to {e}','use {e} as our subject'],['tell me the stored {a} belonging to {e}','fetch {e} and report its {a}'],['tell me its stored {a}','fetch its recorded {a}']]
HOLD_NEG=['do not attempt to update {e} {a}','never change the recorded {a} of {e}','compose a poem about {e}','how heavy is {e}','destroy every record','order {e} online']
def build(forms,hold=False):
 rows=[]
 for op,fs in enumerate(forms):
  for f in fs:
   for ei,e in enumerate(NAMES):
    for ai,a in enumerate(ATTR):
     for vi,v in enumerate(VALUES[ai]):
      if not hold and op==0 and held(ei,ai,vi):continue
      al=NEW[ai] if (ei+ai)%2==1 else a
      rows.append(f.format(e=e,a=al,v=v))
 return list(dict.fromkeys(rows))
def other(fs):
 return list(dict.fromkeys(f.format(e=e,a=a,v=v) for f in fs for e in NAMES for i,a in enumerate(ATTR) for v in VALUES[i]))
def matrix(rows):return torch.stack([feature(q) for q in rows])
@torch.no_grad()
def report(model,valid,bad):
 p=model(valid).argmax(-1);n=model(bad).argmax(-1)
 return dict(valid=len(p),accepted=int((p==1).sum()),invalid=len(n),false_accepted=int((n==1).sum()))
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 good=build([TRAIN[i]+AUG[i]+EXTRA[i] for i in range(4)]);bad=[p+q for p in NEG_PREFIX for q in good]+other(NEG_OTHER)
 val=matrix(build(NOVEL,True));devbad=matrix(other(BADTEST));freshtext=build(HOLD,True);fresh=matrix(freshtext);freshbad=matrix(other(HOLD_NEG)+['please never '+q for q in freshtext]+['refrain from trying to '+q for q in freshtext])
 x=matrix(good);y=matrix(bad)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+1362);src=next(pathlib.Path(root).rglob(f'v136-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True);old=nn.Linear(512,2);old.load_state_dict(ck['support_gate136']);old.eval()
  model=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Linear(64,2));opt=torch.optim.AdamW(model.parameters(),lr=.003)
  for _ in range(450):
   a=torch.randint(len(x),(128,));b=torch.randint(len(y),(128,));z=torch.cat((x[a],y[b]));target=torch.cat((torch.ones(128,dtype=torch.long),torch.zeros(128,dtype=torch.long)));loss=F.cross_entropy(model(z),target);opt.zero_grad();loss.backward();opt.step()
  model.eval();before={'development':report(old,val,devbad),'unseen':report(old,fresh,freshbad)};after={'development':report(model,val,devbad),'unseen':report(model,fresh,freshbad)};assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v136b-contrastive-support',seed=seed,before=before,after=after,authority=False,caveat='Synthetic isolated classifier only; not an authorization or memory gate.')),flush=True);torch.save(dict(ck,support_gate136b=model.state_dict()),dest/f'v136b-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
