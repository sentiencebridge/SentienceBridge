"""Matched V72 encoder training with balanced constructions; held initial pairs and new wording."""
import torch,random,json,sys
from pathlib import Path
from torch.nn import functional as F
from train_text_memory_v72 import Encoder,text_batch,sentences,encode,names,objects
from train_entity_memory_v71 import Model,batch
def novel(e):
    k,o,a,d=map(int,e);a,d,o=names[a],names[d],objects[o]
    return f'{o} belongs to {a} .' if not k else f'{a} gives {d} the {o} .'
def main(root):
    torch.set_num_threads(2);root=Path(root)
    for seed in (7101,7102):
        memory=Model(True);memory.load_state_dict(torch.load(next(root.rglob(f'object_slots-{seed}.pt')),weights_only=True));memory.eval()
        for arm,forms in [('control',(0,1)),('balanced',(0,1,2))]:
            torch.manual_seed(seed+100);m=Encoder();opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=random.Random(seed)
            for i in range(400):
                x,q,y=batch(seed*1000+i,48,4+i%3);t,qt=text_batch(x,q,forms,rng);p,pq=m(t,qt)
                loss=sum(F.cross_entropy(z.flatten(0,1),x[:,:,k].flatten()) for k,z in enumerate(p))+F.cross_entropy(pq,q)
                opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
            m.eval()
            with torch.no_grad():
                for length in (4,8,12):
                    x,q,y=batch(1900000+seed+length,256,length,True)
                    for condition in ('familiar','reverse','novel'):
                        t,qt=text_batch(x,q,(2,) if condition=='reverse' else (0,1),random.Random(seed+length))
                        if condition=='novel':t=torch.tensor([[encode(novel(e)) for e in seq] for seq in x.tolist()])
                        p,pq=m(t,qt);pred=torch.stack([z.argmax(-1) for z in p],-1);qp=pq.argmax(-1)
                        print(json.dumps(dict(protocol='genesis-v73',arm=arm,seed=seed,length=length,condition=condition,event_exact=int(pred.eq(x).all(-1).sum()),event_total=x.shape[0]*length,correct=int(memory(pred,qp).argmax(-1).eq(y).sum()),gold=int(memory(x,q).argmax(-1).eq(y).sum()),total=len(y))),flush=True)
if __name__=='__main__':main(sys.argv[1])
