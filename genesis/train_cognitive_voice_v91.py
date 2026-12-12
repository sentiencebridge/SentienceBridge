"""CPU-only neural verbalizer for structured cognition. Separate from existing Genesis weights."""
import torch,random,json,itertools,sys
from torch import nn
from torch.nn import functional as F
STATUS=('provisionally supported','provisionally rejected','insufficient evidence','contested','unassessed','uncertain')
NAMES=('first','second','base','extra','independent')
def target(s,mask,nxt):
    ids=[x for i,x in enumerate(NAMES) if mask&(1<<i)]
    return ('The claim is '+STATUS[s]+' . '+('Disputed reports : '+' and '.join(ids)+' .' if ids else 'No disputed reports .')+' '+('Check the '+NAMES[nxt]+' report .' if nxt<5 else 'No check selected .'))
ALL=list(itertools.product(range(6),range(32),range(6)))
VOCAB=['<pad>','<start>','<end>']+sorted(set(' '.join(target(*r) for r in ALL).split()))
TOK={w:i for i,w in enumerate(VOCAB)}
def split(r):return (r[0]*37+r[1]*13+r[2]*7)%5==0
def features(rows):
    return torch.tensor([[int(s==i) for i in range(6)]+[int(bool(mask&(1<<i))) for i in range(5)]+[int(nxt==i) for i in range(6)] for s,mask,nxt in rows],dtype=torch.float32)
def labels(rows):
    ys=[[TOK['<start>']]+[TOK[w] for w in target(*r).split()]+[TOK['<end>']] for r in rows];width=max(map(len,ys))
    return torch.tensor([y+[0]*(width-len(y)) for y in ys])
class Voice(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Linear(17,64);self.emb=nn.Embedding(len(VOCAB),32,padding_idx=0);self.gru=nn.GRU(96,64,batch_first=True);self.out=nn.Linear(64,len(VOCAB))
    def forward(self,x,y,h=None):
        z=torch.tanh(self.enc(x));h=z.unsqueeze(0) if h is None else h
        o,h=self.gru(torch.cat((self.emb(y),z[:,None,:].expand(-1,y.shape[1],-1)),dim=-1),h)
        return self.out(o),h
def train(seed,steps=600):
    torch.manual_seed(seed);rng=random.Random(seed);m=Voice();opt=torch.optim.AdamW(m.parameters(),lr=.004);pool=[r for r in ALL if not split(r)]
    for _ in range(steps):
        rows=rng.sample(pool,32);x=features(rows);y=labels(rows);o,_=m(x,y[:,:-1]);loss=F.cross_entropy(o.flatten(0,1),y[:,1:].flatten(),ignore_index=0);opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
    return m.eval()
@torch.no_grad()
def generate(m,rows):
    x=features(rows);y=torch.full((len(rows),1),TOK['<start>']);h=None;out=[[] for _ in rows];ended=set()
    for _ in range(32):
        o,h=m(x,y,h);y=o[:,-1].argmax(-1,keepdim=True)
        for i,v in enumerate(y.flatten().tolist()):
            if i in ended:continue
            if v==TOK['<end>']:ended.add(i)
            else:out[i].append(VOCAB[v])
        if len(ended)==len(rows):break
    return [' '.join(v) for v in out]
def evaluate(m,rows):
    got=generate(m,rows);expected=[target(*r) for r in rows]
    return dict(total=len(rows),exact=sum(a==b for a,b in zip(got,expected)),assessment=sum(a.split(' . ',1)[0]==b.split(' . ',1)[0] for a,b in zip(got,expected)),examples=[dict(expected=b,actual=a) for a,b in zip(got,expected) if a!=b][:3],sample=dict(expected=expected[0],actual=got[0]))
def main():
    torch.set_num_threads(2)
    for seed in (9101,9102):
        m=train(seed);rows=[r for r in ALL if split(r)];print(json.dumps(dict(protocol='genesis-voice-v91',seed=seed,**evaluate(m,rows),authority=False,caveat='New tiny conditional GRU, synthetic structured labels, held combinations not held vocabulary, greedy free word generation, no checkpoint promotion or template used at inference.')),flush=True)
if __name__=='__main__':main()
