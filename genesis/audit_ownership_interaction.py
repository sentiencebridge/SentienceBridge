"""Matched retrieval training with counterfactual ownership questions."""
import json,random,sys,unittest
from pathlib import Path
import torch
from torch import nn
from local_chat import load,generate,format_request
from audit_retrieve_read import Retriever,vector,DIM,VALUES
from audit_retrieval_challenge import VALUES_TEST

TRAIN=[
 (['My name is {}.','I enjoy {}.','I prefer eating {}.'],['My friend is named {}.','My friend enjoys {}.','My friend prefers eating {}.'],['What is my name?','What do I enjoy?','What food do I prefer?'],['What is my friend\'s name?','What does my friend enjoy?','What food does my friend prefer?']),
 (['People call me {}.','I spend weekends {}.','I often order {}.'],['My sibling goes by {}.','My sibling spends weekends {}.','My sibling often orders {}.'],['What do people call me?','How do I spend weekends?','What do I order?'],['What does my sibling go by?','How does my sibling spend weekends?','What does my sibling order?']),
 (['I introduce myself as {}.','My pastime is {}.','My favorite dish is {}.'],['My neighbor introduces herself as {}.','My neighbor\'s pastime is {}.','My neighbor\'s favorite dish is {}.'],['How do I introduce myself?','What is my pastime?','What is my favorite dish?'],['How does my neighbor introduce herself?','What is my neighbor\'s pastime?','What is my neighbor\'s favorite dish?']),
 (['You may address me as {}.','To unwind I like {}.','I like the taste of {}.'],['My friend goes by {}.','To unwind my friend likes {}.','My friend likes the taste of {}.'],['How should you address me?','How do I unwind?','What tastes good to me?'],['How should you address my friend?','How does my friend unwind?','What tastes good to my friend?'])]
TEST=[
 (['On my identification card it says {}.','Outside work my chosen activity is {}.','My first choice at a restaurant is {}.'],['The person next door has the name {}.','The person next door spends free hours {}.','The person next door favors the meal {}.'],['Which identifier belongs to me?','What do I like doing when off work?','Which food would I choose?'],['What should I call the person next door?','Which pastime does the person next door favor?','What would the person next door select to eat?']),
 (['The designation I answer to is {}.','In my spare time I take pleasure in {}.','At supper I tend to choose {}.'],['My cousin is known as {}.','My cousin takes pleasure in {}.','My cousin tends to choose {} at supper.'],['What name should be used for me?','How do I pass my spare hours?','Which meal would I pick?'],['What name should be used for my cousin?','How does my cousin pass spare hours?','Which meal would my cousin pick?'])]
def make_rows(seed,n,styles,values):
    rng=random.Random(seed);out=[]
    for i in range(n):
        q=i%3;own,other,own_q,other_q=styles[i%len(styles)]
        v=[rng.choice(a) for a in values]
        alt=rng.choice([x for x in values[q] if x!=v[q]])
        facts=[own[j].format(v[j]) for j in range(3)]+[other[q].format(alt)]
        order=list(range(4));rng.shuffle(order);sentences=[facts[j] for j in order]
        expected=[f'Your name is {v[0]}.',f'You enjoy {v[1]}.',f'Your favorite food is {v[2]}.'][q]
        for role,question,support in [('self',own_q[q],order.index(q)),('other',other_q[q],order.index(3))]:
            out.append(dict(scene=i,role=role,question=question,sentences=sentences,support=support,expected=expected if role=='self' else None))
    return out
def batch(rs):
    return torch.stack([vector(r['question']) for r in rs]),torch.stack([torch.stack([vector(p) for p in r['sentences']]) for r in rs]),torch.tensor([r['support'] for r in rs])
class Interaction(nn.Module):
    def __init__(self):
        super().__init__();self.q=nn.Linear(DIM,48,bias=False);self.p=nn.Linear(DIM,48,bias=False)
        self.rank=nn.Sequential(nn.Linear(192,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,q,p):
        a=nn.functional.normalize(self.q(q),dim=-1)[:,None,:].expand(-1,p.shape[1],-1)
        b=nn.functional.normalize(self.p(p),dim=-1)
        return self.rank(torch.cat([a,b,a*b,(a-b).abs()],dim=-1)).squeeze(-1)*10
class Tests(unittest.TestCase):
    def test_pairs(self):
        rs=make_rows(1,12,TRAIN,VALUES)
        self.assertEqual(len(rs),24)
        for a,b in zip(rs[::2],rs[1::2]):
            self.assertEqual(a['sentences'],b['sentences']);self.assertNotEqual(a['support'],b['support'])
        q,p,y=batch(rs);self.assertEqual(Interaction()(q,p).shape,(24,4))
    def test_disjoint(self):
        a=make_rows(1,12,TRAIN,VALUES);b=make_rows(2,12,TEST,VALUES_TEST)
        self.assertFalse({r['question'] for r in a}&{r['question'] for r in b})
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,t=load(next(root.rglob('control_contextual_query.pt')),next(root.rglob('tokenizer.json')))
    train=make_rows(340031,192,TRAIN,VALUES);test=make_rows(340041,72,TEST,VALUES_TEST)
    x,p,y=batch(train);tx,tp,ty=batch(test)
    arms={'lexical':(tx[:,None]*tp).sum(-1).argmax(-1)}
    for tag,cls in [('dual',Retriever),('interaction',Interaction)]:
        torch.manual_seed(340031);net=cls();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01);rng=torch.Generator().manual_seed(340037)
        for _ in range(200):
            ix=torch.randperm(len(y),generator=rng)[:32]
            loss=nn.functional.cross_entropy(net(x[ix],p[ix]),y[ix]);assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():arms[tag]=net(tx,tp).argmax(-1)
        torch.save(net.state_dict(),out/(tag+'.pt'))
    arms['oracle']=ty;arms['full']=None
    report={}
    for arm,selected in arms.items():
        records=[]
        for i,r in enumerate(test):
            idx=None if selected is None else int(selected[i])
            record=dict(r,selected=idx,retrieval_correct=idx==r['support'])
            if r['role']=='self':
                ctx=' '.join(r['sentences']) if idx is None else r['sentences'][idx]
                a=generate(m,t,format_request(ctx,r['question']))
                record.update(answer=a['answer'],correct=a['answer'].casefold()==r['expected'].casefold())
            records.append(record)
        a=[r for r in records if r['role']=='self'];b=[r for r in records if r['role']=='other']
        report[arm]=dict(self_retrieval=sum(r['retrieval_correct'] for r in a) if selected is not None else None,other_retrieval=sum(r['retrieval_correct'] for r in b) if selected is not None else None,paired_retrieval=sum(a['retrieval_correct'] and b['retrieval_correct'] for a,b in zip(records[::2],records[1::2])) if selected is not None else None,generated_correct=sum(r['correct'] for r in a),generated_total=len(a),examples=a[:2]+[r for r in a if not r['correct']][:2])
        (out/(arm+'.json')).write_text(json.dumps(records,indent=2))
    summary=dict(protocol='genesis-ownership-interaction-v1',training_rows=len(train),test_rows=len(test),results=report,caveat='Matched dual and compact interaction rankers trained from scratch on same paired ownership examples and steps. Test wording families disjoint from this training; test values reused from retrieval challenge. Lexical baseline and perfect-support diagnostic. Only self questions generated; other-person retrieval evaluated separately. No pretrained external model or production change.')
    print(json.dumps(summary),flush=True);(out/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
