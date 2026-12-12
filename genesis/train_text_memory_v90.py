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
        flat=t.reshape(-1,t.shape[-1]);n=flat.ge(vocab[names[0]]) & flat.le(vocab[names[-1]])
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
def missing_batch(seed,n,length):
    rng=random.Random(seed);events=[];observed=[];unseen=[];labels=[]
    for _ in range(n):
        absent=rng.randrange(O);owners={};seq=[]
        for _ in range(length):
            obj=rng.choice([i for i in range(O) if i!=absent])
            if obj not in owners:
                a=rng.randrange(N);d=a;k=0
            else:
                a=owners[obj];d=rng.choice([i for i in range(N) if i!=a]);k=1
            owners[obj]=d;seq.append([k,obj,a,d])
        q=rng.choice(sorted(owners));events.append(seq);observed.append(q);unseen.append(absent);labels.append(owners[q])
    return tuple(torch.tensor(x) for x in (events,observed,unseen,labels))
def encode_query(s):
    ids=[vocab[w] for w in s.split()];assert len(ids)<=16
    return ids+[0]*(16-len(ids))
def noisy_query(q,mode,offset=1):
    out=[]
    for j in q.tolist():
        base=f'who owns the {objects[j]} now ?' if mode!='has_prefix' and mode!='has_suffix' else f'who has the {objects[j]} now ?'
        noise=f'the {objects[(j+offset)%O]} .'
        if mode=='long_flank':
            out.append(encode_query(f'the {objects[(j+offset)%O]} . the {objects[(j+2)%O]} . '+base+f' the {objects[(j+1)%O]} .'))
        elif mode=='reverse_flank':
            out.append(encode_query(f'{objects[(j+offset)%O]} . the {objects[j]} belongs to who ? {objects[(j+(offset%3)+1)%O]} .'))
        elif mode=='reverse':
            out.append(encode_query(f'the {objects[j]} belongs to who ? {objects[(j+offset)%O]} .'))
        elif mode=='reverse_prefix':
            out.append(encode_query(f'{objects[(j+offset)%O]} . the {objects[j]} belongs to who ?'))
        elif mode=='flank':
            # Two distinct distractors; exact ten-token input, no truncation.
            other=objects[(j+offset%3+1)%O] if offset%3!=2 else objects[(j+1)%O]
            out.append(encode_query(f'{objects[(j+offset)%O]} . '+base+f' {other} .'))
        else:out.append(encode_query(base if mode=='plain' else base+' '+noise if mode in ('suffix','has_suffix') else noise+' '+base))
    return torch.tensor(out)
def main(root):
    torch.set_num_threads(2);root=Path(root)
    for seed in (7101,7102):
        memory=Model(True);memory.load_state_dict(torch.load(next(root.rglob(f'object_slots-{seed}.pt')),weights_only=True));memory.eval()
        for arm in ('balanced_replay','long_replay'):
            torch.manual_seed(seed+100);m=Pointer()
            opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=random.Random(seed)
            for i in range(400):
                x,q,y=batch(seed*1000+i,48,4+i%3);t,qt=text_batch(x,q,(0,1,2),rng)
                mask=[[rng.random() for _ in seq] for seq in x.tolist()]
                if True:
                    for bi,seq in enumerate(x.tolist()):
                        for ti,e in enumerate(seq):
                            if mask[bi][ti]<.25:t[bi,ti]=torch.tensor(encode(alternate(e)))
                            elif mask[bi][ti]<.5:t[bi,ti]=torch.tensor(encode(novel(e)))
                            elif mask[bi][ti]<.75:t[bi,ti]=torch.tensor(encode(distract(e,offset=1+(bi+ti+i)%2)))
                            elif mask[bi][ti]<.875:t[bi,ti]=torch.tensor(encode(person_noise(e)))
                if i%2==0:
                    mode=('suffix','prefix','reverse','reverse_prefix')[i//2%4] if arm=='balanced_replay' else ('suffix','prefix','reverse','reverse_prefix','long_flank')[i//2%5]
                    qt=noisy_query(q,mode,1+i%3)
                p,pq=m(t,qt)
                loss=sum(F.cross_entropy(z.flatten(0,1),x[:,:,k].flatten()) for k,z in enumerate(p))+F.cross_entropy(pq,q)
                opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
            m.eval()
            def features(x,q,fn,absent=None,front=False,query_mode='plain'):
                t=torch.tensor([[encode(fn(e) if absent is None else (('the '+objects[int(absent[j])]+' . '+novel(e)) if front else (novel(e)+' the '+objects[int(absent[j])]+' .'))) for e in seq] for j,seq in enumerate(x.tolist())])
                qt=noisy_query(q,query_mode,3)
                with torch.no_grad():
                    p,pq=m(t,qt);pred=torch.stack([z.argmax(-1) for z in p],-1);qp=pq.argmax(-1)
                    # Neural evidence scores; max aggregation and query identity are inductive biases.
                    scores=p[1].softmax(-1).gather(-1,qp[:,None,None].expand(-1,x.shape[1],1)).squeeze(-1)
                    f=torch.stack([scores.max(-1).values,scores.mean(-1)],-1)
                return f,pred,qp
            torch.manual_seed(seed+200);head=nn.Linear(2,1);optim=torch.optim.AdamW(head.parameters(),lr=.04)
            for step in range(120):
                x,q,u,y=missing_batch(9200000+seed*1000+step,32,4+step%3)
                f,_,_=features(x,q,novel);g,_,_=features(x,u,novel)
                logits=head(torch.cat([f,g])).flatten();labels=torch.cat([torch.ones(len(q)),torch.zeros(len(u))])
                loss=F.binary_cross_entropy_with_logits(logits,labels);optim.zero_grad();loss.backward();optim.step()
            head.eval()
            with torch.no_grad():
                for length in (4,12,48):
                    x,q,u,y=missing_batch(10100000+seed+length,192,length)
                    for name,fn in [('plain',novel),('suffix',novel),('prefix',novel),('has_prefix',novel),('has_suffix',novel),('flank',novel),('reverse',novel),('reverse_prefix',novel),('reverse_flank',novel),('long_flank',novel)]:
                        absent=u if name.startswith('missing_') else None
                        f,pred,qp=features(x,q,fn,query_mode=name);g,_,up=features(x,u,fn,query_mode=name)
                        known=head(f).flatten().gt(0);unknown=head(g).flatten().gt(0)
                        rule=(pred[:,:,1]==qp[:,None]).any(-1);rule_u=(pred[:,:,1]==up[:,None]).any(-1)
                        print(json.dumps(dict(protocol='genesis-v90',arm=arm,seed=seed,query_correct=int(qp.eq(q).sum()+up.eq(u).sum()),query_total=2*len(y),length=length,condition=name,known_correct=int((known&memory(pred,qp).argmax(-1).eq(y)).sum()),known_total=len(y),unknown_rejected=int((~unknown).sum()),unknown_total=len(y),rule_known=int((rule&memory(pred,qp).argmax(-1).eq(y)).sum()),rule_unknown=int((~rule_u).sum()),event_exact=int(pred.eq(x).all(-1).sum()),event_total=x.shape[0]*length)),flush=True)
    print(json.dumps(dict(caveat='Learned binary head over max and mean neural object probabilities; explicit pooling and typed identity routing, frozen memory, synthetic missing-object questions, matched balanced curriculum vs reverse replay; held reversed flanking combination, structured syntax only. No open-world claims or checkpoint promotion.')))
if __name__=='__main__':main(sys.argv[1])
