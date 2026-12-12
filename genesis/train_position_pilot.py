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
from audit_position_v45 import prompts as old_prompts

TRAIN_H=['washing old windows','drawing small houses','growing yellow roses','making paper planes','playing folk music','repairing wooden chairs','collecting glass bottles','reading history books']
TRAIN_F=['baked white fish','roasted orange peppers','hot bean soup','fresh peach salad','grilled green peppers','spiced white rice','sweet plum cake','toasted rye bread']
TEST_H=['folding paper cranes','restoring garden benches','making silver rings','sketching river banks','growing white lilies','playing brass trumpet','collecting sea glass','reading science journals']
TEST_F=['baked lemon salmon','roasted golden beets','hot mushroom soup','fresh pear salad','grilled red onions','spiced wild rice','sweet cherry tart','toasted sesame rolls']
def make_scenes(seed,split,n):
    rng=random.Random(seed)
    names=['Bano Rilu','Kenu Zalo','Feri Pamu','Denu Lomi','Vanu Keri','Jalo Numu','Sali Runo','Tenu Mavi'] if split=='train' else ['Zeri Balu','Meri Daku','Panu Veli','Ralu Nemi','Tulo Beni','Kali Jenu','Leri Famu','Nolu Savi']
    hobbies,foods=(TRAIN_H,TRAIN_F) if split=='train' else (TEST_H,TEST_F)
    combos=list(itertools.product(range(8),range(8),range(2)));rng.shuffle(combos)
    result=[]
    for i,(a,b,k) in enumerate(combos[:n]):
        activity=hobbies[b] if k==0 else hobbies[a]
        if k==0:
            facts=[f'The name on my personal card is {names[a]}.',f'The activity I choose in my free time is {activity}.']
            qs=['What name is on my personal card?','What activity do I choose in my free time?']
            answers=[f'Your name is {names[a]}.',f'You enjoy {activity}.']
        else:
            facts=[f'The activity I choose in my free time is {activity}.',f'The dish I would choose first is {foods[b]}.']
            qs=['What activity do I choose in my free time?','Which dish would I choose first?']
            answers=[f'You enjoy {activity}.',f'Your favorite food is {foods[b]}.']
        result.append((i,facts,qs,answers))
    return result
def row(scene,q,reverse):
    i,facts,qs,answers=scene
    ordered=list(reversed(facts)) if reverse else facts
    return dict(scene=i,question=q,reverse=bool(reverse),answer_position=1 if q==int(reverse) else 2,prompt='Human: '+' '.join(ordered)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+qs[q]+'<query_end>\nGenesis:',expected=answers[q])
def rows(scene,balanced,base):
    return [row(scene,q,base if not balanced else v) for q in range(2) for v in (False,True)]
def replay(seed,n):
    rng=random.Random(seed);out=[]
    for _ in range(n):
        a,b,c,d=rng.sample(['Nari','Kulo','Tero','Bami','Semu','Riko','Malo','Deni'],4)
        obj,other=rng.sample(['book','cup','hat','kite','lamp','bag','ball','chair'],2)
        out.append(dict(prompt=f'Human: {a} owns a {obj}. {a} gives the {obj} to {b}. {d} owns a {other}. {b} gives the {obj} to {c}. <query_start>Who owns the {obj} now?<query_end>\nGenesis:',expected=c+'.'))
    return out
class Tests(unittest.TestCase):
    def test_matching(self):
        s=make_scenes(6,'train',1)[0];a=rows(s,False,False);b=rows(s,True,False)
        self.assertEqual([r['expected'] for r in a],[r['expected'] for r in b]);self.assertEqual(len(b),4)
        self.assertEqual(len({r['prompt'] for r in a}),2);self.assertEqual(len({r['prompt'] for r in b}),4)
    def test_split(self):
        a=[r['prompt'] for s in make_scenes(6,'train',100) for r in rows(s,True,False)]
        b=[r['prompt'] for s in make_scenes(7,'test',36) for r in rows(s,True,False)]
        self.assertEqual(len(set(a)),400);self.assertFalse(set(a)&set(b));self.assertFalse(set(a)&{r['prompt'] for r in old_prompts()})
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))));tok.save(str(out/'tokenizer.json'))
    ck=torch.load(next(root.rglob('control_best.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    train=make_scenes(6,'train',100);fresh=[r for s in make_scenes(7,'test',36) for r in rows(s,True,False)]
    old=list(old_prompts());retention=replay(7822,48)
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
        if 'answer_position' in rs[0]:
            summary.update(both=sum(a['correct'] and b['correct'] for a,b in zip(outrows[::2],outrows[1::2])),pairs=len(rs)//2,by_position={str(p):sum(r['correct'] for r in outrows if r['answer_position']==p) for p in (1,2)})
        print(json.dumps(summary),flush=True);print(json.dumps(dict(arm=tag,suite=label,examples=[r for r in outrows if not r['correct']][:4])),flush=True)
        (out/(tag+'_'+label+'.json')).write_text(json.dumps(dict(summary=summary,rows=outrows),indent=2))
    for tag in ('baseline','control','balanced'):
        torch.manual_seed(6130)
        m=SpanGateGenesis(cfg);m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model'])
        if tag!='baseline':
            rng=random.Random(6131);opt=torch.optim.AdamW(m.parameters(),lr=2e-5)
            for step in range(1,181):
                scene=rng.choice(train);base=bool(rng.randrange(2));rs=rows(scene,tag=='balanced',base)+replay(rng.randrange(2**30),2)
                m.train();x,y=batch(rs);_,loss=m(x,y)
                assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
                if step%60==0:print(json.dumps(dict(arm=tag,step=step,loss=float(loss))),flush=True)
            torch.save(dict(ck,model=m.state_dict(),position_steps=180,intervention=tag),out/(tag+'_position.pt'))
        for label,rs in [('old',old),('fresh',fresh),('retention',retention)]:evaluate(m,tag,rs,label)
    print(json.dumps(dict(protocol='genesis-position-augmentation-v1',caveat='Small matched synthetic fine-tuning pilot; fixed steps, duplicated control rows vs order variants, previously inspected audit plus new values, narrow retention test, no general-language promotion.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
