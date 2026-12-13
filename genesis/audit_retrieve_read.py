"""Learn separate sentence retrieval, then let frozen Genesis generate."""
import json,random,re,sys,unittest,zlib
from pathlib import Path
import torch
from torch import nn
from local_chat import load,generate,format_request
from audit_learned_correctness import TRAIN,VALID
from audit_value_transfer import VALUES

TEST=[
 (['I can be identified by {}.','When work is over I like {}.','The dish I would happily order is {}.'],['Which name identifies me?','How do I spend my hours off work?','What meal would I order?']),
 (['You may refer to me as {}.','My favorite way to pass an evening is {}.','I particularly savor {}.'],['How would someone refer to me?','What pastime fills my evenings?','Which dish do I savor?']),
 (['The name written on my badge is {}.','For recreation I practice {}.','Of all meals my first pick is {}.'],['What is written on my badge?','How do I spend recreation time?','Which meal is my first pick?'])]
NEW_VALUES=[
 ['Pori Zema','Balu Teri','Kemi Nalo','Daku Reni','Savi Muro','Tulo Paki'],
 ['painting glass lamps','reading ancient maps','weaving blue baskets','restoring wooden boats','growing red tulips','playing folk guitar'],
 ['roasted green beans','grilled lemon chicken','fresh orange tart','baked herb potatoes','spiced carrot soup','sweet plum bread']]
def scenes(seed,n,styles,values):
    rng=random.Random(seed);rows=[]
    for i in range(n):
        v=[rng.choice(p) for p in values];f,q=styles[i%len(styles)]
        facts=[f[j].format(v[j]) for j in range(3)]
        order=list(range(3));rng.shuffle(order)
        for j in range(3):
            rows.append(dict(scene=i,question=q[j],sentences=[facts[k] for k in order],support=order.index(j),expected=[f'Your name is {v[0]}.',f'You enjoy {v[1]}.',f'Your favorite food is {v[2]}.'][j]))
    return rows

DIM=1024
def vector(text):
    words=re.findall(r'[a-z0-9]+',text.lower())
    x=torch.zeros(DIM)
    grams=['w:'+w for w in words]+['b:'+a+' '+b for a,b in zip(words,words[1:])]
    grams+=['c:'+w[i:i+3] for w in words for i in range(len(w)-2)]
    for g in grams:x[zlib.crc32(g.encode())%DIM]+=1
    return nn.functional.normalize(x,dim=0)
def batch(rows):
    q=torch.stack([vector(r['question']) for r in rows])
    p=torch.stack([torch.stack([vector(s) for s in r['sentences']]) for r in rows])
    y=torch.tensor([r['support'] for r in rows])
    return q,p,y
class Retriever(nn.Module):
    def __init__(self):
        super().__init__();self.q=nn.Linear(DIM,48,bias=False);self.p=nn.Linear(DIM,48,bias=False)
    def forward(self,q,p):
        a=nn.functional.normalize(self.q(q),dim=-1)
        b=nn.functional.normalize(self.p(p),dim=-1)
        return (a[:,None,:]*b).sum(-1)*10
class Tests(unittest.TestCase):
    def test_rows(self):
        rs=scenes(1,3,TEST,NEW_VALUES);self.assertEqual(len(rs),9)
        self.assertTrue(all(0<=r['support']<len(r['sentences']) for r in rs))
        self.assertEqual(batch(rs)[1].shape,(9,3,DIM))
    def test_vector(self):
        self.assertTrue(torch.equal(vector('hello world'),vector('hello world')))
        self.assertAlmostEqual(float(vector('hello world').norm()),1.,places=5)
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(320031)
    m,t=load(next(root.rglob('control_contextual_query.pt')),next(root.rglob('tokenizer.json')))
    train=scenes(320031,96,TRAIN,VALUES);valid=scenes(320037,24,VALID,VALUES);test=scenes(320041,48,TEST,NEW_VALUES)
    assert not {r['question'] for r in train}&{r['question'] for r in test}
    assert not {v for a in VALUES for v in a}&{v for a in NEW_VALUES for v in a}
    x,p,y=batch(train);vx,vp,vy=batch(valid);tx,tp,ty=batch(test)
    retriever=Retriever();opt=torch.optim.AdamW(retriever.parameters(),lr=.003,weight_decay=.01)
    for step in range(160):
        ix=torch.randperm(len(y))[:32];loss=nn.functional.cross_entropy(retriever(x[ix],p[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
    retriever.eval()
    with torch.no_grad():
        valid_hit=int(retriever(vx,vp).argmax(-1).eq(vy).sum())
        lexical=(tx[:,None,:]*tp).sum(-1).argmax(-1)
        dense=retriever(tx,tp).argmax(-1)
    results={}
    for arm,choices in [('full',None),('lexical',lexical),('learned',dense),('oracle',ty)]:
        records=[]
        for i,r in enumerate(test):
            idx=None if choices is None else int(choices[i])
            context=' '.join(r['sentences']) if idx is None else r['sentences'][idx]
            a=generate(m,t,format_request(context,r['question']))
            records.append(dict(r,selected=idx,answer=a['answer'],correct=a['answer'].casefold()==r['expected'].casefold()))
        summary=dict(total=len(records),correct=sum(r['correct'] for r in records),retrieval_correct=None if choices is None else sum(r['selected']==r['support'] for r in records),examples=records[:2]+[r for r in records if not r['correct']][:2])
        results[arm]=summary;(out/(arm+'.json')).write_text(json.dumps(records,indent=2))
    torch.save(retriever.state_dict(),out/'retriever.pt')
    report=dict(protocol='genesis-retrieve-read-v1',validation_retrieval=dict(correct=valid_hit,total=len(valid)),results=results,caveat='Frozen Genesis control; learned dual encoder uses hashed lexical features, trained from scratch on synthetic question/sentence labels. Test templates and values disjoint from this retriever training; earlier Genesis training overlap not exhaustively audited. Oracle support is diagnostic only, not an inference capability. No external model, no deployment.')
    print(json.dumps(report),flush=True);(out/'summary.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
