"""Learn a sentence-to-event encoder; reuse frozen V71 recurrent memory.
Templated text and known vocabulary, not free-form Genesis integration."""
import torch,random,json,sys
from pathlib import Path
from torch import nn
import torch.nn.functional as F
from train_entity_memory_v71 import Model,batch,N,O
names=['Nari','Kulo','Tero','Bami','Semu','Riko','Malo','Deni']
objects=['ball','book','cup','chair']
words=['<pad>','owns','a','has','the','belongs','to','gives','hands','receives','from','who','now','?','.',*names,*objects]
vocab={v:i for i,v in enumerate(words)}
def encode(s):
    ids=[vocab[v] for v in s.split()];assert len(ids)<=10
    return ids+[0]*(10-len(ids))
def sentences(e,form):
    k,o,a,d=map(int,e);a,d,o=names[a],names[d],objects[o]
    if not k:return [f'{a} owns a {o} .',f'{a} has the {o} .',f'the {o} belongs to {a} .'][form]
    return [f'{a} gives the {o} to {d} .',f'{a} hands the {o} to {d} .',f'{d} receives the {o} from {a} .'][form]
def text_batch(x,q,forms,rng):
    text=torch.tensor([[encode(sentences(e,rng.choice(forms))) for e in seq] for seq in x.tolist()])
    query=torch.tensor([encode(f'who owns the {objects[int(o)]} now ?') for o in q])
    return text,query
class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(len(words),16,padding_idx=0);self.gru=nn.GRU(16,32,batch_first=True);self.heads=nn.ModuleList(nn.Linear(32,k) for k in (2,O,N,N));self.q=nn.Linear(32,O)
    def rep(self,t):
        flat=t.reshape(-1,10);h,_=self.gru(self.emb(flat));return h[torch.arange(len(flat)),flat.ne(0).sum(1)-1].reshape(*t.shape[:-1],32)
    def forward(self,t,q):
        h=self.rep(t);return [head(h) for head in self.heads],self.q(self.rep(q))
def main(root,out):
    torch.set_num_threads(2);root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    for seed in (7101,7102):
        torch.manual_seed(seed+100);m=Encoder();opt=torch.optim.AdamW(m.parameters(),lr=.003);memory=Model(True);memory.load_state_dict(torch.load(next(root.rglob(f'object_slots-{seed}.pt')),weights_only=True));memory.eval()
        rng=random.Random(seed)
        for i in range(400):
            x,q,y=batch(seed*1000+i,48,4+i%3);t,qt=text_batch(x,q,(0,1),rng);p,pq=m(t,qt)
            loss=sum(F.cross_entropy(z.flatten(0,1),x[:,:,k].flatten()) for k,z in enumerate(p))+F.cross_entropy(pq,q)
            opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
        m.eval()
        with torch.no_grad():
            for forms in ((0,1),(2,)):
                for length in (4,8,12):
                    x,q,y=batch(880000+seed+length,256,length,True);t,qt=text_batch(x,q,forms,random.Random(seed+length));p,pq=m(t,qt)
                    pred=torch.stack([z.argmax(-1) for z in p],-1);qp=pq.argmax(-1)
                    result=dict(protocol='genesis-text-memory-v72',seed=seed,forms=forms,length=length,total=256,event_exact=int(pred.eq(x).all(-1).sum()),event_total=x.shape[0]*length,question_correct=int(qp.eq(q).sum()),neural_correct=int(memory(pred,qp).argmax(-1).eq(y).sum()),gold_event_correct=int(memory(x,q).argmax(-1).eq(y).sum()))
                    print(json.dumps(result),flush=True)
        torch.save(m.state_dict(),out/f'encoder-{seed}.pt')
    print(json.dumps(dict(protocol='genesis-text-memory-v72-summary',caveat='Supervised event and query encoder, frozen V71 memory, known words and sentence boundaries. Form 2 has unseen constructions and words with no training exposures, expected hard shift. Not natural language model integration.')))
if __name__=='__main__':main(*sys.argv[1:])
