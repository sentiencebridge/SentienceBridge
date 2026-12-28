"""Matched supporting-fact attention pilot; annotations are training only."""
import itertools,random,json,sys,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from contextual_query_model import ContextualQueryGenesis
from evaluate_dialogue_greedy import answer
from audit_position_transfer import prompts as transfer_prompts, reasoning as transfer_reasoning
from train_position_pilot import replay
from audit_value_transfer import make_rows as transfer_rows

TRAIN_H=['washing old windows','drawing small houses','growing yellow roses','making paper planes','playing folk music','repairing wooden chairs','collecting glass bottles','reading history books']
TRAIN_F=['baked white fish','roasted orange peppers','hot bean soup','fresh peach salad','grilled green peppers','spiced white rice','sweet plum cake','toasted rye bread']
TEST_H=['folding paper cranes','restoring garden benches','making silver rings','sketching river banks','growing white lilies','playing brass trumpet','collecting sea glass','reading science journals']
TEST_F=['baked lemon salmon','roasted golden beets','hot mushroom soup','fresh pear salad','grilled red onions','spiced wild rice','sweet cherry tart','toasted sesame rolls']
# Disjoint fact and question templates; no held-out text enters training.
FACTS=[
 ['The name on my personal card is {}.','The activity I choose in my free time is {}.','The dish I would choose first is {}.'],
 ['You may address me as {}.','For relaxation I usually spend time {}.','The meal I like most is {}.'],
 ['I am known by the name {}.','My favorite pastime is {}.','I most enjoy eating {}.'],
 ['My friends call me {}.','I spend weekends {}.','I prefer to eat {}.'],
 ['Please remember that I go by {}.','For fun I often find myself {}.','My preferred dish is {}.']]
QUESTIONS=[
 ['What name is on my personal card?','What activity do I choose in my free time?','Which dish would I choose first?'],
 ['What should you call me?','How do I like to relax?','What meal do I like most?'],
 ['What is my name?','What is my favorite pastime?','What do I most enjoy eating?'],
 ['What do my friends call me?','How do I spend weekends?','What food do I prefer?'],
 ['What name do I go by?','What do I often do for fun?','What is my preferred dish?']]
EVAL_FACTS=['I introduce myself to strangers as {}.','Whenever I have leisure hours I spend them {}.','Given a menu I am happiest with {}.']
EVAL_QUESTIONS=['Which name should appear on my badge?','Which pursuit do I favor outside work?','What dish would make me happiest?']
NAMES=['Bano Rilu','Kenu Zalo','Feri Pamu','Denu Lomi','Vanu Keri','Jalo Numu','Sali Runo','Tenu Mavi']
EVAL_NAMES=['Zeri Balu','Meri Daku','Panu Veli','Ralu Nemi','Tulo Beni','Kali Jenu','Leri Famu','Nolu Savi']
def example(values,order,q,fact_styles,question_style):
    fs=[(FACTS[fact_styles[j]][j] if fact_styles[j]>=0 else EVAL_FACTS[j]).format(values[j]) for j in range(3)]
    question=QUESTIONS[question_style][q] if question_style>=0 else EVAL_QUESTIONS[q]
    expected=[f'Your name is {values[0]}.',f'You enjoy {values[1]}.',f'Your favorite food is {values[2]}.'][q]
    return dict(prompt='Human: '+' '.join(fs[j] for j in order)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+question+'<query_end>\nGenesis:',expected=expected,position=order.index(q)+1,question=q,support=fs[q],value=values[q])
def train_batch(rng,diverse):
    values=[rng.choice(NAMES),rng.choice(TRAIN_H),rng.choice(TRAIN_F)]
    order=list(range(3));rng.shuffle(order)
    # Both arms consume identical draws and see identical facts, questions by intent,
    # order, answer labels, replay, and number of examples.
    styles=[rng.randrange(5) for _ in range(3)]
    qs=[rng.randrange(5) for _ in range(3)]
    return [example(values,order,q,styles if diverse else [0]*3,qs[q] if diverse else 0) for q in range(3)]
def add_distractor(r,rng,training=True):
    q=r['question']
    pools=[NAMES,TRAIN_H,TRAIN_F] if training else [
        ['Faro Veni','Lumi Pako','Zeno Rali','Daku Teri'],
        ['painting blue boats','making silver bowls','reading travel books','repairing old lamps'],
        ['roasted red carrots','fresh orange salad','grilled white turkey','baked lemon bread']]
    v=rng.choice([x for x in pools[q] if x!=r['value'] and x not in r['prompt']])
    forms=(
        ['My friend goes by {}.','My friend enjoys {}.','My friend prefers to eat {}.'],
        ['A neighbor is named {}.','A neighbor spends free time {}.','A neighbor likes the dish {}.']
    ) if training else (
        ['The person next door introduces themselves as {}.','The person next door passes the time {}.','The person next door likes eating {}.'],
    )
    sentence=rng.choice(forms)[q].format(v)
    p=r['prompt']
    if rng.randrange(2):p=p.replace('\nGenesis: Thanks for sharing.',' '+sentence+'\nGenesis: Thanks for sharing.',1)
    else:p=p.replace('Human: ','Human: '+sentence+' ',1)
    assert p.count(sentence)==1 and p.count(r['support'])==1
    return dict(r,prompt=p,negative=sentence,negative_value=v)
def hard_batch(rng):
    return [add_distractor(r,rng) for r in train_batch(rng,True)]
def start_margin(pointer,positive,negative):
    assert positive and negative and not set(positive)&set(negative)
    p=pointer[positive].sum().clamp_min(1e-30)
    n=pointer[negative].sum().clamp_min(1e-30)
    return torch.nn.functional.softplus(1.+n.log()-p.log())
def fresh():
    rng=random.Random(7217)
    combos=list(itertools.product(range(8),repeat=3));rng.shuffle(combos)
    out=[]
    for a,b,c in combos[:24]:
        values=[EVAL_NAMES[a],TEST_H[b],TEST_F[c]]
        for order in [(0,1,2),(1,2,0),(2,0,1)]:
            for q in range(3):
                for label,fs,qs in [('seen_families',[1,3,4],2),('new_question',[1,3,4],-1),('new_fact',[-1]*3,2),('both_new',[-1]*3,-1)]:
                    out.append(dict(example(values,order,q,fs,qs),suite=label))
    return out
def contrastive_loss(q,labels):
    z=torch.nn.functional.normalize(q,dim=1)
    scores=z@z.T/.2
    diagonal=torch.eye(len(q),dtype=torch.bool,device=q.device)
    same=labels[:,None].eq(labels[None,:])&~diagonal
    assert same.sum(1).min()>0
    logp=scores-torch.logsumexp(scores.masked_fill(diagonal,-torch.inf),dim=1,keepdim=True)
    return -(logp.masked_fill(~same,0).sum(1)/same.sum(1)).mean()
def novel():
    rng=random.Random(82317)
    fs=['For identification you can use the name {}.','Whenever my schedule is open I like to be {}.','Of all the things I can eat I favor {}.']
    qs=['Under which name would I register?','What fills my spare hours?','What do I find most delicious?']
    names=['Haru Veni','Jeri Maku','Ralo Numi','Kalo Deni','Tami Zoru','Palo Neki']
    hobbies=['painting coastal landscapes','knitting warm scarves','building bird houses','reading travel guides','making glass beads','playing tenor saxophone']
    foods=['spiced pumpkin stew','lemon couscous salad','fresh berry tart','grilled red peppers','baked herb trout','roasted sweet corn']
    out=[]
    for i in range(24):
        v=[rng.choice(names),rng.choice(hobbies),rng.choice(foods)]
        for order in [(0,1,2),(1,2,0),(2,0,1)]:
            for q in range(3):
                p='Human: '+' '.join(fs[j].format(v[j]) for j in order)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+qs[q]+'<query_end>\nGenesis:'
                out.append(dict(prompt=p,expected=[f'Your name is {v[0]}.',f'You enjoy {v[1]}.',f'Your favorite food is {v[2]}.'][q],position=order.index(q)+1))
    return out
def support_indices(prompt,support,offsets):
    assert prompt.count(support)==1
    start=prompt.index(support);end=start+len(support)
    return [i for i,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
def evidence_loss(logp,mask):
    assert logp.shape==mask.shape and mask.any(1).all()
    return -torch.logsumexp(logp.masked_fill(~mask,-torch.inf),dim=1).mean()
def new_suite():
    # New wording, held out entirely from optimization.
    rng=random.Random(92713)
    fs=['The designation I use personally is {}.','A way I happily pass the time is {}.','My top choice when hungry is {}.']
    qs=['What should I write as my personal identifier?','Which thing do I do for pleasure?','What would I most like to have for dinner?']
    combos=list(itertools.product(range(8),repeat=3));rng.shuffle(combos)
    out=[]
    for a,b,c in combos[:24]:
        v=[EVAL_NAMES[a],TEST_H[b],TEST_F[c]]
        for order in [(0,1,2),(1,2,0),(2,0,1)]:
            for q in range(3):
                p='Human: '+' '.join(fs[j].format(v[j]) for j in order)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+qs[q]+'<query_end>\nGenesis:'
                out.append(dict(prompt=p,expected=[f'Your name is {v[0]}.',f'You enjoy {v[1]}.',f'Your favorite food is {v[2]}.'][q],position=order.index(q)+1))
    return out
def aligned_start(r,pe,ae):
    # Tokenization can differ by context. Only supervise matching token IDs
    # overlapping the value's character spans, never invent a correspondence.
    start=r['prompt'].index(r['support'])+r['support'].index(r['value'])
    end=start+len(r['value'])
    answer=' '+r['expected']+'\n<end>'
    a=answer.index(r['value']);b=a+len(r['value'])
    src=[i for i,(l,h) in enumerate(pe.offsets) if h>l and l<end and h>start]
    tgt=[i for i,(l,h) in enumerate(ae.offsets) if h>l and l<b and h>a]
    if not src or not tgt:return None
    j=tgt[0]
    indices=[i for i in src[:1] if pe.ids[i]==ae.ids[j]]
    return (len(pe.ids)+j-1,indices) if indices else None
class Tests(unittest.TestCase):
    def test_hard_negative(self):
        r=hard_batch(random.Random(17))[0]
        self.assertNotEqual(r['value'],r['negative_value'])
        self.assertIn(r['negative'],r['prompt'])
        p=torch.tensor([.8,.1,.1],requires_grad=True)
        loss=start_margin(p,[0],[1]);self.assertLess(float(loss),float(start_margin(p,[1],[0])));loss.backward();self.assertTrue(torch.isfinite(p.grad).all())
    def test_alignment(self):
        from types import SimpleNamespace
        r=dict(prompt='name Bob',support='name Bob',value='Bob',expected='Bob.')
        pe=SimpleNamespace(ids=[2,3],offsets=[(0,4),(5,8)])
        ae=SimpleNamespace(ids=[3,4],offsets=[(1,4),(4,5)])
        self.assertEqual(aligned_start(r,pe,ae),(1,[1]))
        ae.ids[0]=9;self.assertIsNone(aligned_start(r,pe,ae))
    def test_evidence(self):
        self.assertEqual(support_indices('abc def ghi','def',[(0,3),(4,7),(8,11)]),[1])
        mask=torch.tensor([[True,False,False]])
        a=torch.tensor([[3.,0.,0.]],requires_grad=True)
        b=torch.tensor([[0.,3.,0.]])
        loss=evidence_loss(a.log_softmax(1),mask)
        self.assertLess(float(loss),float(evidence_loss(b.log_softmax(1),mask)))
        loss.backward();self.assertTrue(torch.isfinite(a.grad).all())
        self.assertEqual(len({r['prompt'] for r in new_suite()}),216)
    def test_contrast(self):
        labels=torch.tensor([0,1,2,0,1,2]);good=torch.eye(3).repeat(2,1).requires_grad_();bad=torch.ones(6,3)
        loss=contrastive_loss(good,labels);self.assertLess(float(loss),float(contrastive_loss(bad,labels)));loss.backward();self.assertTrue(torch.isfinite(good.grad).all())
    def test_matched(self):
        for seed in range(30):
            a=train_batch(random.Random(seed),False);b=train_batch(random.Random(seed),True)
            self.assertEqual([(r['expected'],r['position']) for r in a],[(r['expected'],r['position']) for r in b])
    def test_holdout(self):
        rs=fresh();self.assertEqual(len(rs),864);self.assertEqual(len({r['prompt'] for r in rs}),864)
        for q in range(3):
            self.assertTrue(all(EVAL_QUESTIONS[q]!=v[q] for v in QUESTIONS))
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))));tok.save(str(out/'tokenizer.json'))
    ck=torch.load(next(root.rglob('control_alignment.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    transfer=list(transfer_prompts());fresh_rows=fresh()
    suites=[(w,[r for r in transfer if r['wording']==w]) for w in ('familiar','new')]+[(w,[r for r in fresh_rows if r['suite']==w]) for w in ('seen_families','new_question','new_fact','both_new')]+[('reasoning',list(transfer_reasoning())),('novel_both',novel()),('new_support_transfer',new_suite())]
    held=[r for r in transfer_rows() if r['kind']=='base']
    rng_eval=random.Random(280041)
    suites=[('fresh_transfer',held),('fresh_hard_negative',[add_distractor(r,rng_eval,False) for r in held]),('reasoning',list(transfer_reasoning())),('both_new',[r for r in fresh_rows if r['suite']=='both_new'])]
    def batch(rs):
        seq=[];targets=[]
        for r in rs:
            p=tok.encode(r['prompt']).ids;a=tok.encode(' '+r['expected']+'\n<end>').ids;f=p+a
            assert len(f)<=cfg.context+1
            seq.append(f[:-1]);targets.append([-100]*(len(p)-1)+a)
        L=max(map(len,seq))
        return torch.tensor([x+[0]*(L-len(x)) for x in seq]),torch.tensor([y+[-100]*(L-len(y)) for y in targets])
    @torch.no_grad()
    def evaluate(m,tag,rs,label):
        m.eval();outrows=[]
        for r in rs:
            assert len(tok.encode(r['prompt']).ids)+24<=cfg.context
            actual=answer(m,tok,r['prompt'],max_tokens=24)
            outrows.append(dict(r,actual=actual,correct=actual.casefold()==r['expected'].casefold()))
        summary=dict(arm=tag,suite=label,total=len(rs),correct=sum(r['correct'] for r in outrows))
        if 'position' in rs[0]:summary.update(by_position={str(p):sum(r['correct'] for r in outrows if r['position']==p) for p in (1,2,3)})
        print(json.dumps(summary),flush=True);print(json.dumps(dict(arm=tag,suite=label,examples=[r for r in outrows if not r['correct']][:4])),flush=True)
        (out/(tag+'_'+label+'.json')).write_text(json.dumps(dict(summary=summary,rows=outrows),indent=2))
    for tag in ('control','contextual_query'):
        torch.manual_seed(6130)
        m=SpanGateGenesis(cfg) if tag=='control' else ContextualQueryGenesis(cfg)
        m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id']
        loaded=m.load_state_dict(ck['model'],strict=(tag=='control'))
        assert not loaded.unexpected_keys
        if tag=='contextual_query':
            assert set(loaded.missing_keys)=={'context_query.weight'}
            assert torch.count_nonzero(m.context_query.weight)==0
            original=SpanGateGenesis(cfg);original.boundary_id=m.boundary_id;original.end_question_id=m.end_question_id;original.load_state_dict(ck['model'])
            original.eval();m.eval()
            test_prompt=tok.encode(held[0]['prompt']).ids
            ids=torch.tensor([test_prompt])
            with torch.no_grad():
                a,_=original(ids);b,_=m(ids)
                assert torch.allclose(a,b,atol=1e-5,rtol=1e-5)
                suffix=tok.encode(' Your name is a test.').ids
                extended=torch.tensor([test_prompt+suffix])
                assert extended.shape[1]<=cfg.context
                c,_=m(extended)
                assert torch.allclose(b,c[:,:len(test_prompt)],atol=2e-5,rtol=2e-5)
            del original
            # Keep initialization of sampling and any stochastic training
            # operations identical after restoring either architecture.
        torch.manual_seed(6130)
        if tag!='baseline':
            rng=random.Random(6131);opt=torch.optim.AdamW(m.parameters(),lr=2e-5)
            for step in range(1,121):
                rs=train_batch(rng,True)+hard_batch(rng)+replay(rng.randrange(2**30),3)
                m.train();x,y=batch(rs);_,loss=m(x,y)
                assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
                if step%60==0:print(json.dumps(dict(arm=tag,step=step,loss=float(loss))),flush=True)
            torch.save(dict(ck,model=m.state_dict(),contextual_query_steps=120,intervention=tag),out/(tag+'_contextual_query.pt'))
        for label,rs in suites:evaluate(m,tag,rs,label)
    print(json.dumps(dict(protocol='genesis-contextual-query-v1',caveat='Matched continuation from ordinary control_alignment checkpoint, identical augmented examples, replay, steps and language objective. Experimental architecture adds a zero-initialized projection of causal contextual question states to the original pooled lexical question. Checks initial log-probability equivalence and prefix causality. Previously inspected transfer benchmarks and new ownership augmentation; no independent replication or promotion.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
