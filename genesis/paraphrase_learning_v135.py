"""V135: learn lexical and syntactic variation; matched frozen baseline, untouched phrase families."""
import sys,pathlib,json,torch
from torch.nn import functional as F
import composition_v134 as v
from paraphrase_diagnostic_v134b import FRESH
from write_isolation_v133 import Memory133
from frozen_lexical_v116 import digest
AUG=[
 ['assign {e} a {a} of {v}','update {e} so its {a} becomes {v}','make the {a} of {e} equal {v}','store {v} as the {a} for {e}','set {a} for {e} to {v}'],
 ['switch focus to {e}','consider {e} next','turn attention toward {e}','use {e} as the topic','let us discuss {e}'],
 ['retrieve the {a} for {e}','which {a} does {e} have','describe {e} and its {a}','provide the {a} belonging to {e}','what value is recorded for {e} {a}'],
 ['retrieve the current {a} for it','which {a} does it have','describe its {a}','provide the recorded value of its {a}','what value is recorded for its {a}']]
# Entire distinct wording families, never included in training.
UNSEEN=[
 ['for {e} put {v} in the {a} field','revise the {a} belonging to {e} to {v}'],
 ['direct our attention to {e}','the subject now is {e}'],
 ['give the stored {a} value belonging to {e}','which value does {e} have for {a}'],
 ['give the stored value of its {a}','which value does it have for {a}']]
ALIASES={'status':['status','state'],'location':['location','position'],'priority':['priority','urgency'],'condition':['condition','quality']}
def rows():
 for op,forms in enumerate(v.TRAIN):
  for e in range(4):
   for a in range(4):
    for z in range(4):
     if op==0 and v.held(e,a,z):continue
     for f in forms+AUG[op]:
      for alias in ALIASES[v.ATTR[a]]:
       yield v.feature(f.format(e=v.NAMES[e],a=alias,v=v.VALUES[a][z])),(op,a if op!=1 else -100,e if op!=3 else -100,z if op==0 else -100)
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True);orig=v.TEST
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+135);p=next(pathlib.Path(root).rglob(f'v134-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  m=v.Parse();m.load_state_dict(ck['composition_parser']);d=v.Decode();d.load_state_dict(ck['composition_decoder']);d.eval()
  mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=v.Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score():
   m.eval();result={}
   for name,forms in [('familiar',orig),('development',FRESH),('unseen',UNSEEN)]:
    v.TEST=forms;result[name]=v.evaluate(m,d,mem,att,seed+7350000,128)
   v.TEST=orig;return result
  before=score();m.train();data=list(rows());x=torch.stack([q[0] for q in data]);y=torch.tensor([q[1] for q in data]);opt=torch.optim.AdamW(m.parameters(),lr=.004)
  for _ in range(600):
   j=torch.randint(len(x),(256,));loss=sum(F.cross_entropy(z,y[j,i],ignore_index=-100) for i,z in enumerate(m(x[j])));opt.zero_grad();loss.backward();opt.step()
  after=score();v.TEST=orig
  assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v135-learned-paraphrase',seed=seed,training_rows=len(data),before=before,after=after,authority=False,caveat='Frozen decoder and memory; synthetic concepts, additional learned aliases, independent wording-family holdout; no open-domain claim.')),flush=True)
  torch.save(dict(ck,composition_parser=m.state_dict()),dest/f'v135-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
