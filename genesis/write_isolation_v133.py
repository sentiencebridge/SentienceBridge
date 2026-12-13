"""V133 hard write isolation and learned slot contents; preserve parser and decoder.
Explicit focus routing is an architectural guard, not learned semantics."""
import sys,json,pathlib,torch
from torch import nn
from torch.nn import functional as F
from composition_v132 import Parse,Decode,Attention,evaluate
from contextual_memory_v121 import Memory as OldMemory,data
from entity_attention_v125 import canonical,focus_targets
from frozen_lexical_v116 import digest
class Memory133(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRUCell(5,24);self.read=nn.Linear(24,5)
 def forward(self,x):
  b,t,_=x.shape;h=torch.zeros(b,4,24,device=x.device);f=torch.zeros(b,dtype=torch.long,device=x.device);out=[]
  for i in range(t):
   o,e,v=x[:,i].unbind(-1);mask=F.one_hot(e,4).bool();z=F.one_hot(v,5).float()[:,None,:].expand(-1,4,-1)
   cand=self.cell(z.reshape(-1,5),h.reshape(-1,24)).reshape(b,4,24)
   h=torch.where(((o==0)[:,None]&mask)[:,:,None],cand,h);f=torch.where(o<2,e,f);ref=torch.where(o==2,e,f)
   out.append((self.read(h)*F.one_hot(ref,4).float()[:,:,None]).sum(1))
  return torch.stack(out,1)
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+133);src=next(pathlib.Path(root).rglob(f'v132-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True)
  parser=Parse();parser.load_state_dict(ck['composition_parser']);parser.eval();dec=Decode();dec.load_state_dict(ck['composition_decoder']);dec.eval()
  old=OldMemory();old.load_state_dict(ck['memory']);old.eval();oa=Attention();oa.load_state_dict(ck['attention']);oa.eval()
  mem=Memory133();att=Attention();opt=torch.optim.AdamW([*mem.parameters(),*att.parameters()],lr=.008);x,y=data(seed+133,1024,48);fy=focus_targets(x);x=canonical(x)
  for _ in range(300):
   j=torch.randint(len(x),(32,));loss=F.cross_entropy(mem(x[j]).flatten(0,1),y[j].flatten(),ignore_index=-100)+F.cross_entropy(att(x[j]).flatten(0,1),fy[j].flatten());opt.zero_grad();loss.backward();opt.step()
  mem.eval();att.eval();baseline=evaluate(parser,dec,old,oa,seed+5330000);candidate=evaluate(parser,dec,mem,att,seed+5330000);assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v133-write-isolation',seed=seed,baseline=baseline,candidate=candidate,authority=False,caveat='Hard per-slot write mask and deterministic focus for value retrieval; learned recurrent slot contents and separate learned attention; frozen three-attribute parser and decoder.')),flush=True)
  torch.save(dict(ck,memory133=mem.state_dict(),attention133=att.state_dict(),source_sha256=h),p/f'v133-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
