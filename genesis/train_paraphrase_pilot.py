"""Matched evidence-order augmentation pilot from frozen V45 control.
No answer labels or reordering rule at inference. Separate train and evaluation vocabularies.
"""
import itertools,random,json,sys,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from audit_position_transfer import prompts as transfer_prompts, reasoning as transfer_reasoning
from train_position_pilot import replay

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
    return dict(prompt='Human: '+' '.join(fs[j] for j in order)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+question+'<query_end>\nGenesis:',expected=expected,position=order.index(q)+1,question=q)
def train_batch(rng,diverse):
    values=[rng.choice(NAMES),rng.choice(TRAIN_H),rng.choice(TRAIN_F)]
    order=list(range(3));rng.shuffle(order)
    # Both arms consume identical draws and see identical facts, questions by intent,
    # order, answer labels, replay, and number of examples.
    styles=[rng.randrange(5) for _ in range(3)]
    qs=[rng.randrange(5) for _ in range(3)]
    return [example(values,order,q,styles if diverse else [0]*3,qs[q] if diverse else 0) for q in range(3)]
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
class Tests(unittest.TestCase):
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
    ck=torch.load(next(root.rglob('balanced_position.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    transfer=list(transfer_prompts());fresh_rows=fresh()
    suites=[(w,[r for r in transfer if r['wording']==w]) for w in ('familiar','new')]+[(w,[r for r in fresh_rows if r['suite']==w]) for w in ('seen_families','new_question','new_fact','both_new')]+[('reasoning',list(transfer_reasoning()))]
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
    for tag in ('baseline','control','diverse'):
        torch.manual_seed(6130)
        m=SpanGateGenesis(cfg);m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model'])
        if tag!='baseline':
            rng=random.Random(6131);opt=torch.optim.AdamW(m.parameters(),lr=2e-5)
            for step in range(1,241):
                rs=train_batch(rng,tag=='diverse')+replay(rng.randrange(2**30),3)
                m.train();x,y=batch(rs);_,loss=m(x,y)
                assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
                if step%60==0:print(json.dumps(dict(arm=tag,step=step,loss=float(loss))),flush=True)
            torch.save(dict(ck,model=m.state_dict(),paraphrase_steps=240,intervention=tag),out/(tag+'_paraphrase.pt'))
        for label,rs in suites:evaluate(m,tag,rs,label)
    print(json.dumps(dict(protocol='genesis-paraphrase-pilot-v1',caveat='Matched 240-step pilot from balanced position checkpoint. Independent fact and question template draws. Previously inspected transfer audit plus new held-out templates and values. Narrow synthetic reasoning retention, not open language competence.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
