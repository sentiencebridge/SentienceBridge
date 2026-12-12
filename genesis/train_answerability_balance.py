"""Matched no-answer training from the preserved Genesis control checkpoint."""
import json,random,sys,unittest
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_contextual_query import FACTS,QUESTIONS,NAMES,TRAIN_H,TRAIN_F,train_batch
from train_position_pilot import replay
from audit_position_transfer import reasoning
UNKNOWN='I do not know.'
TRAIN_OTHER=[['My friend is called {}.','My friend enjoys {}.','My friend likes to eat {}.'],['My neighbor goes by {}.','My neighbor spends time {}.','My neighbor prefers {}.']]
TEST_FACT=['For identification I use {}.','A pursuit I find enjoyable is {}.','My preferred supper would be {}.']
TEST_Q=['What should appear on my identification badge?','How do I like to spend leisure hours?','Which dinner would I select?']
TEST_OTHER=['The person next door is known as {}.','The person next door takes pleasure in {}.','The person next door would order {}.']
TEST_VALUES=[['Zavo Peni','Malu Keri','Seno Vali','Rami Joku'],['repairing ceramic bowls','drawing winter trees','reading old letters','making wooden toys'],['roasted purple potatoes','grilled garlic fish','fresh plum salad','baked cherry tart']]
def scene(rng,training):
    pools=[NAMES,TRAIN_H,TRAIN_F] if training else TEST_VALUES
    vals=[rng.choice(a) for a in pools]
    missing=rng.randrange(3)
    if training:
        facts=[rng.choice(FACTS)[i].format(v) for i,v in enumerate(vals)]
        qs=[rng.choice(QUESTIONS)[i] for i in range(3)]
        other=rng.choice(TRAIN_OTHER)[missing].format(vals[missing])
    else:
        facts=[TEST_FACT[i].format(v) for i,v in enumerate(vals)]
        qs=TEST_Q
        other=TEST_OTHER[missing].format(vals[missing])
    expected=[f'Your name is {vals[0]}.',f'You enjoy {vals[1]}.',f'Your favorite food is {vals[2]}.']
    order=list(range(3));rng.shuffle(order)
    complete=' '.join(facts[j] for j in order)
    absent=' '.join(other if j==missing else facts[j] for j in order)
    known=(missing+1)%3
    return dict(complete=dict(prompt=format_request(complete,qs[missing]),expected=expected[missing]),known=dict(prompt=format_request(absent,qs[known]),expected=expected[known]),unknown=dict(prompt=format_request(absent,qs[missing]),expected=UNKNOWN),missing=missing)
def pack(rows,tok,limit):
    xs=[];ys=[]
    for r in rows:
        p=tok.encode(r['prompt']).ids;a=tok.encode(' '+r['expected']+'\n<end>').ids
        seq=p+a;assert len(seq)<=limit+1
        xs.append(seq[:-1]);ys.append([-100]*(len(p)-1)+a)
    width=max(map(len,xs))
    return torch.tensor([x+[0]*(width-len(x)) for x in xs]),torch.tensor([y+[-100]*(width-len(y)) for y in ys])
class Tests(unittest.TestCase):
    def test_counterfactual(self):
        s=scene(random.Random(7),True)
        self.assertEqual(s['unknown']['expected'],UNKNOWN)
        self.assertNotEqual(s['known']['expected'],UNKNOWN)
        self.assertEqual(s['complete']['prompt'].split('<query_start>')[1],s['unknown']['prompt'].split('<query_start>')[1])
        self.assertNotEqual(s['complete']['prompt'],s['unknown']['prompt'])
    def test_split(self):
        a=scene(random.Random(9),True);b=scene(random.Random(9),False)
        self.assertNotEqual(a['complete']['prompt'],b['complete']['prompt'])
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    checkpoint=next(root.rglob('paired_abstention.pt'));tokenizer=next(root.rglob('tokenizer.json'))
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    tok=None
    eval_rng=random.Random(390041);held=[scene(eval_rng,False) for _ in range(48)]
    suites={k:[s[k] for s in held] for k in ('complete','known','unknown')}
    suites['reasoning']=list(reasoning())
    suites['open_domain']=[dict(prompt=format_request('',q),expected=UNKNOWN) for q in ['What is the meaning of life?','Why is the sky blue?','What will happen tomorrow?','What is the capital of a country?','How do stars form?']]
    for arm in ('baseline','uniform','answer_weighted'):
        torch.manual_seed(390031);m,tok=load(checkpoint,tokenizer);tok.save(str(out/'tokenizer.json'))
        if arm!='baseline':
            rng=random.Random(390037);opt=torch.optim.AdamW(m.parameters(),lr=3e-5)
            for step in range(160):
                s=scene(rng,True);t=scene(rng,True)
                rs=[s['known'],s['unknown'],s['complete']]+train_batch(rng,True)+replay(rng.randrange(2**30),3)
                x,y=pack(rs,tok,m.config.context);m.train();logp,_=m(x);valid=y.ne(-100);safe=y.masked_fill(~valid,0);nll=-logp.gather(-1,safe.unsqueeze(-1)).squeeze(-1);row=(nll*valid).sum(1)/valid.sum(1).clamp_min(1);weights=torch.ones_like(row);weights[0]=2.0 if arm=='answer_weighted' else 1.0;weights[2]=2.0 if arm=='answer_weighted' else 1.0;loss=(row*weights).sum()/weights.sum();assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
                if (step+1)%80==0:print(json.dumps(dict(arm=arm,step=step+1,loss=float(loss))),flush=True)
            torch.save(dict(ck,model=m.state_dict(),paired_abstention_steps=160,intervention=arm),out/(arm+'_abstention.pt'))
        for name,rows in suites.items():
            records=[]
            for r in rows:
                a=generate(m,tok,r['prompt'])
                records.append(dict(r,actual=a['answer'],correct=a['answer'].casefold()==r['expected'].casefold(),abstained=a['answer'].casefold()==UNKNOWN.casefold()))
            summary=dict(arm=arm,suite=name,total=len(rows),correct=sum(r['correct'] for r in records),abstained=sum(r['abstained'] for r in records))
            print(json.dumps(dict(summary,examples=records[:2]+[r for r in records if not r['correct']][:2])),flush=True)
            (out/(arm+'_'+name+'.json')).write_text(json.dumps(dict(summary=summary,rows=records),indent=2))
    print(json.dumps(dict(protocol='genesis-answerability-balance-v1',caveat='Frozen paired checkpoint, matched scenes, 160 CPU steps and replay, per-row normalized loss in both trained arms. Answer-weighted arm doubles known and complete row loss while retaining unknown and replay. Fresh scene draws with prior heldout wording; no deployment or independent real-world replication.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
