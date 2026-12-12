"""Learned object-addressed recurrent memory vs ordinary GRU on structured events.
Inspired by Henaff et al. EntNet. This is a separate neural module, not language model integration."""
import torch,json,random,sys
from pathlib import Path
from torch import nn
import torch.nn.functional as F
N,O,H=8,4,32
def batch(seed,n,length,held=False):
    rng=random.Random(seed);events=[];questions=[];labels=[]
    for _ in range(n):
        # Disjoint object/person pair sets for initial observations.
        owners={};seq=[]
        for t in range(length):
            obj=rng.randrange(O)
            if obj not in owners:
                actor=rng.choice([a for a in range(N) if (a+obj)%2==int(held)])
                dest=actor;kind=0
            else:
                actor=owners[obj];dest=rng.choice([a for a in range(N) if a!=actor]);kind=1
            owners[obj]=dest;seq.append([kind,obj,actor,dest])
        q=rng.choice(sorted(owners));events.append(seq);questions.append(q);labels.append(owners[q])
    return tuple(torch.tensor(x) for x in (events,questions,labels))
class Model(nn.Module):
    def __init__(self,slots):
        super().__init__();self.slots=slots
        self.enc=nn.Linear(2+O+2*N,H)
        self.cell=nn.GRUCell(H,H)
        self.head=nn.Sequential(nn.Linear(H+O,H),nn.Tanh(),nn.Linear(H,N))
    def forward(self,x,q):
        b=x.size(0);state=x.new_zeros((b,O if self.slots else 1,H),dtype=torch.float)
        for e in x.unbind(1):
            v=torch.cat([F.one_hot(e[:,0],2),F.one_hot(e[:,1],O),F.one_hot(e[:,2],N),F.one_hot(e[:,3],N)],1).float()
            z=self.enc(v).tanh()
            if self.slots:
                h=self.cell(z[:,None,:].expand(-1,O,-1).reshape(-1,H),state.reshape(-1,H)).reshape(b,O,H)
                mask=F.one_hot(e[:,1],O).bool().unsqueeze(-1);state=torch.where(mask,h,state)
            else:state=self.cell(z,state[:,0])[:,None,:]
        selected=state[torch.arange(b),q] if self.slots else state[:,0]
        return self.head(torch.cat([selected,F.one_hot(q,O).float()],1))
def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    results=[]
    for seed in (7101,7102,7103):
      for slots in (False,True):
        torch.manual_seed(seed);m=Model(slots);opt=torch.optim.AdamW(m.parameters(),lr=.003)
        for i in range(350):
            x,q,y=batch(seed*1000+i,64,4+i%3)
            loss=F.cross_entropy(m(x,q),y);opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
        m.eval();scores={}
        with torch.no_grad():
          for length in (4,8,12):
            x,q,y=batch(990000+seed+length,512,length,True);scores[str(length)]=int((m(x,q).argmax(1)==y).sum())
        r=dict(seed=seed,arm='object_slots' if slots else 'global_gru',params=sum(p.numel() for p in m.parameters()),correct=scores,total_per_length=512);results.append(r);print(json.dumps(dict(protocol='genesis-memory-v71',**r)),flush=True)
        torch.save(m.state_dict(),out/f"{r['arm']}-{seed}.pt")
    (out/'results.json').write_text(json.dumps(results))
    print(json.dumps(dict(protocol='genesis-memory-v71-summary',caveat='Explicit structured events and object routing, not free-form text or existing Genesis weights. Matched parameter counts and training batches, held initial pair split and longer sequences. No promotion.')))
if __name__=='__main__':main(sys.argv[1])
