"""Learned role pointers over typed entity tokens; matched V73 training, no new checkpoint."""
import torch,random,json,sys
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from train_text_memory_v72 import Encoder,text_batch,encode,names,objects,vocab,words
from train_text_memory_v73 import novel
from train_entity_memory_v71 import Model,batch,N,O
class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(words)+2,16,padding_idx=0)
        self.gru=nn.GRU(16,16,batch_first=True,bidirectional=True)
        self.kind=nn.Linear(32,2)
        self.role=nn.Linear(32,3)
    def rep(self,t):
        flat=t.reshape(-1,10);n=flat.ge(vocab[names[0]]) & flat.le(vocab[names[-1]])
        o=flat.ge(vocab[objects[0]]) & flat.le(vocab[objects[-1]])
        typed=torch.where(n,len(words),torch.where(o,len(words)+1,flat))
        h,_=self.gru(self.emb(typed))
        mean=(h*flat.ne(0).unsqueeze(-1)).sum(1)/flat.ne(0).sum(1,keepdim=True)
        s=self.role(h)
        def logits(k,ids):
            mask=flat[:,:,None]==torch.tensor(ids)[None,None,:]
            return s[:,:,k,None].masked_fill(~mask,-1e4).amax(1).reshape(*t.shape[:-1],len(ids))
        return self.kind(mean).reshape(*t.shape[:-1],2),logits(0,[vocab[x] for x in objects]),logits(1,[vocab[x] for x in names]),logits(2,[vocab[x] for x in names])
    def forward(self,t,q):
        return self.rep(t),self.rep(q)[1]
def alternate(e):
    k,o,a,d=map(int,e);a,d,o=names[a],names[d],objects[o]
    return f'the {o} {a} has .' if not k else f'to {d} {a} gives the {o} .'
def held_order(e):
    k,o,a,d=map(int,e);a,d,o=names[a],names[d],objects[o]
    return f'{o} belongs to {a} .' if not k else f'the {o} {a} gives to {d} .'
def distract(e,front=False,offset=1):
    base=novel(e)
    other=objects[(int(e[1])+offset)%O]
    return ('the '+other+' . '+base) if front else (base+' the '+other+' .')
def person_noise(e,front=False):
    other=next(n for i,n in enumerate(names) if i not in (int(e[2]),int(e[3])))
    base=novel(e)
    return other+' . '+base if front else base+' '+other+' .'
def combined(e):
    other=next(n for i,n in enumerate(names) if i not in (int(e[2]),int(e[3])))
    return other+' . '+novel(e)+' '+objects[(int(e[1])+3)%O]+' .'
def main(root):
    torch.set_num_threads(2);root=Path(root)
    for seed in (7101,7102):
        memory=Model(True);memory.load_state_dict(torch.load(next(root.rglob(f'object_slots-{seed}.pt')),weights_only=True));memory.eval()
        for arm in ('short_curriculum','mixed_length'):
            torch.manual_seed(seed+100);m=Pointer()
            opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=random.Random(seed)
            for i in range(400):
                x,q,y=batch(seed*1000+i,48,4+i%3 if arm=='short_curriculum' else (4,5,6,8,12)[i%5]);t,qt=text_batch(x,q,(0,1,2),rng)
                mask=[[rng.random() for _ in seq] for seq in x.tolist()]
                if True:
                    for bi,seq in enumerate(x.tolist()):
                        for ti,e in enumerate(seq):
                            if mask[bi][ti]<.25:t[bi,ti]=torch.tensor(encode(alternate(e)))
                            elif mask[bi][ti]<.5:t[bi,ti]=torch.tensor(encode(novel(e)))
                            elif mask[bi][ti]<.75:t[bi,ti]=torch.tensor(encode(distract(e,offset=1+(bi+ti+i)%2)))
                            elif mask[bi][ti]<.875:t[bi,ti]=torch.tensor(encode(person_noise(e)))
                p,pq=m(t,qt)
                loss=sum(F.cross_entropy(z.flatten(0,1),x[:,:,k].flatten()) for k,z in enumerate(p))+F.cross_entropy(pq,q)
                opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
            m.eval()
            with torch.no_grad():
                for length in (12,24,48):
                    x,q,y=batch(8900000+seed+length,96,length,True)
                    for condition in ('familiar','reverse','novel','new_order','held_order','suffix_distractor','prefix_distractor','new_object_pair','new_pair_prefix','person_suffix','person_prefix','combined'):
                        t,qt=text_batch(x,q,(2,) if condition=='reverse' else (0,1),random.Random(seed+length))
                        if condition in ('novel','new_order','held_order','suffix_distractor','prefix_distractor','new_object_pair','new_pair_prefix','person_suffix','person_prefix','combined'):
                            fn={'novel':novel,'new_order':alternate,'held_order':held_order,'suffix_distractor':distract,'prefix_distractor':lambda e:distract(e,True),'new_object_pair':lambda e:distract(e,offset=3),'new_pair_prefix':lambda e:distract(e,True,3),'person_suffix':person_noise,'person_prefix':lambda e:person_noise(e,True),'combined':combined}[condition]
                            t=torch.tensor([[encode(fn(e)) for e in seq] for seq in x.tolist()])
                        p,pq=m(t,qt);pred=torch.stack([z.argmax(-1) for z in p],-1);qp=pq.argmax(-1)
                        last=torch.stack([seq[seq[:,1].eq(obj)][-1,3] for seq,obj in zip(x,q)])
                        assert last.eq(y).all()
                        print(json.dumps(dict(protocol='genesis-v80',arm=arm,seed=seed,params=sum(p.numel() for p in m.parameters()),length=length,condition=condition,event_exact=int(pred.eq(x).all(-1).sum()),event_total=x.shape[0]*length,roles_correct=pred.eq(x).sum((0,1)).tolist(),correct=int(memory(pred,qp).argmax(-1).eq(y).sum()),gold=int(memory(x,q).argmax(-1).eq(y).sum()),total=len(y))),flush=True)
    print(json.dumps(dict(caveat='Typed known entity tokens and explicit identity copying are inductive biases, not open vocabulary or free-form language. Matched pointer architecture; matched typed role pointer curriculum with distractor tokens; short vs mixed-length encoder curriculum; frozen memory, 24 and 48 event sequences beyond training; equal updates but unequal token exposure; artificial fragments not unrestricted language. No checkpoint promotion.')))
if __name__=='__main__':main(sys.argv[1])
