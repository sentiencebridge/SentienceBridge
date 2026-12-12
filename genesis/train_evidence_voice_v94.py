"""V94 specialized neural explanation head for explicit decision records.
No inference of a rationale from an assessment label. Previous V93 unchanged.
"""
import random,json,torch
from torch import nn
from torch.nn import functional as F
from train_cognitive_voice_v91 import Voice
REASONS=('no_policy','disagreement','missing','conflict','agreement')
NUM=('zero','one','two','three')
ALL=[(0,4,0)]+[(1,k,0) for k in range(4)]+[(r,k,i) for r in (2,3) for k in range(1,4) for i in range(1,k+1)]+[(4,k,k) for k in range(4)]
HELD={(1,2,0),(2,3,2),(3,3,1),(4,2,2)}
def target(row):
    r,k,i=row
    if r==0:return 'No calibrated rule was available .'
    if r==1:return 'The reports disagree . Required anchors : '+NUM[k]+' .'
    if r==2:return 'Required anchor '+NUM[i]+' was unavailable . Required anchors : '+NUM[k]+' .'
    if r==3:return 'Required anchor '+NUM[i]+' disagreed with the reports . Required anchors : '+NUM[k]+' .'
    return 'The reports agree . Matching required anchors : '+NUM[k]+' .'
VOCAB=['<pad>','<start>','<end>']+sorted(set(' '.join(target(r) for r in ALL).split()))
TOK={w:i for i,w in enumerate(VOCAB)}
def features(rows):
    return torch.tensor([[int(r==j) for j in range(5)]+[int(k==j) for j in range(5)]+[int(i==j) for j in range(4)] for r,k,i in rows],dtype=torch.float32)
def encode_record(d):
    if set(d)!={'schema','required','authority','accepted','reason','anchor'} or d['schema']!='cognitive.decision.v46' or d['authority'] is not False or type(d['accepted']) is not bool or d['reason'] not in REASONS:raise ValueError('invalid record')
    r=REASONS.index(d['reason']);k=d['required'];i=d['anchor']
    if k is not None and type(k) is not int or i is not None and type(i) is not int:raise ValueError('invalid integer')
    if (r==0)!=(k is None) or (r in (0,1))!=(i is None):raise ValueError('invalid missing fields')
    row=(r,4 if k is None else k,0 if i is None else i)
    if row not in ALL or d['accepted']!=(r==4):raise ValueError('inconsistent record')
    return row
class Explain(Voice):
    def __init__(self):
        super().__init__();self.enc=nn.Linear(14,64);self.emb=nn.Embedding(len(VOCAB),32,padding_idx=0);self.out=nn.Linear(64,len(VOCAB))
def train(seed):
    torch.manual_seed(seed);rng=random.Random(seed);m=Explain();opt=torch.optim.AdamW(m.parameters(),lr=.004);pool=[r for r in ALL if r not in HELD]
    for _ in range(500):
        rows=rng.choices(pool,k=32);seq=[[TOK['<start>']]+[TOK[w] for w in target(r).split()]+[TOK['<end>']] for r in rows];width=max(map(len,seq));y=torch.tensor([v+[0]*(width-len(v)) for v in seq]);o,_=m(features(rows),y[:,:-1]);loss=F.cross_entropy(o.flatten(0,1),y[:,1:].flatten(),ignore_index=0);opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
    return m.eval()
@torch.no_grad()
def generate(m,rows):
    x=features(rows);y=torch.full((len(rows),1),TOK['<start>']);h=None;out=[[] for r in rows];ended=set()
    for _ in range(24):
        o,h=m(x,y,h);y=o[:,-1].argmax(-1,keepdim=True)
        for i,v in enumerate(y.flatten().tolist()):
            if i in ended:continue
            if v==TOK['<end>']:ended.add(i)
            else:out[i].append(VOCAB[v])
        if len(ended)==len(rows):break
    return [' '.join(v) for v in out]
def evaluate(m,rows):
    got=generate(m,rows);return dict(total=len(rows),exact=sum(a==target(r) for a,r in zip(got,rows)),samples=[dict(record=r,expected=target(r),actual=a) for r,a in zip(rows,got)][:8])
def main():
    torch.set_num_threads(2)
    for seed in (9401,9402):
        m=train(seed);print(json.dumps(dict(protocol='genesis-explain-v94',seed=seed,seen=evaluate(m,[r for r in ALL if r not in HELD]),held=evaluate(m,sorted(HELD)),authority=False,caveat='Specialized neural head, finite synthetic decision vocabulary, four held combinations; no live cognitive service or open conversation.')),flush=True)
if __name__=='__main__':main()
