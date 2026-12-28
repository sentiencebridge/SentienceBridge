"""Frozen checkpoint evaluation: new phrasing and three-fact interference.
No fine tuning, answer labels or evidence sorting at inference.
"""
import sys,json,random,itertools,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer

def prompts():
    rng=random.Random(61992)
    names=['Davi Nulo','Melo Vani','Rina Soru','Falo Meni','Nero Tali','Tera Buno','Kalu Miro','Beri Lano']
    hobbies=['polishing river stones','weaving wool baskets','painting mountain scenes','repairing old clocks','growing orange orchids','playing classical cello','collecting vintage coins','reading astronomy books']
    foods=['roasted butternut squash','fresh plum salad','warm tomato soup','grilled rainbow trout','baked purple potatoes','spiced lentil rice','sweet apricot tart','toasted pumpkin seeds']
    combos=list(itertools.product(range(8),repeat=3));rng.shuffle(combos)
    for i,(a,b,c) in enumerate(combos[:24]):
        values=[names[a],hobbies[b],foods[c]]
        expected=[f'Your name is {values[0]}.',f'You enjoy {values[1]}.',f'Your favorite food is {values[2]}.']
        for wording in ('familiar','new'):
            facts=([f'The name on my personal card is {values[0]}.',f'The activity I choose in my free time is {values[1]}.',f'The dish I would choose first is {values[2]}.'] if wording=='familiar' else
                [f'When people introduce me they say {values[0]}.',f'My preferred way to spend a quiet afternoon is {values[1]}.',f'If I could order only one meal I would pick {values[2]}.'])
            qs=(['What name is on my personal card?','What activity do I choose in my free time?','Which dish would I choose first?'] if wording=='familiar' else
                ['How should someone introduce me?','What do I like doing on quiet afternoons?','Which meal would I order above all others?'])
            for order in [(0,1,2),(1,2,0),(2,0,1)]:
                for q in range(3):
                    p='Human: '+' '.join(facts[j] for j in order)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+qs[q]+'<query_end>\nGenesis:'
                    yield dict(scene=i,wording=wording,position=order.index(q)+1,question=q,prompt=p,expected=expected[q],value=values[q],other=[v for j,v in enumerate(values) if j!=q])
def reasoning():
    rng=random.Random(61993)
    names=['Nalu','Vero','Benu','Dako','Pali','Temi','Karo','Sulo']
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    for i in range(60):
        a,b,c,d,e,f=rng.sample(names,6);obj,other=rng.sample(objects,2)
        p=f'Human: {a} owns a {obj}. {e} owns a {other}. {a} gives the {obj} to {b}. {b} gives the {obj} to {c}. {e} gives the {other} to {f}. {c} gives the {obj} to {d}. <query_start>Who owns the {obj} now?<query_end>\nGenesis:'
        yield dict(scene=i,wording='reasoning',prompt=p,expected=d+'.')
class Tests(unittest.TestCase):
    def test_design(self):
        rs=list(prompts());self.assertEqual(len(rs),432);self.assertEqual(len({r['prompt'] for r in rs}),432)
        for w in ('familiar','new'):
            for q in range(3):
                for p in (1,2,3):
                    self.assertEqual(sum(r['wording']==w and r['question']==q and r['position']==p for r in rs),24)
def main(pilot,prior,out):
    pilot,prior,out=map(Path,(pilot,prior,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(next(pilot.rglob('tokenizer.json'))))
    rs=list(prompts())+list(reasoning())
    for arm,root,name in [('baseline',prior,'control_best.pt'),('control',pilot,'control_position.pt'),('balanced',pilot,'balanced_position.pt')]:
        ck=torch.load(next(root.rglob(name)),map_location='cpu',weights_only=True)
        m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
        result=[]
        with torch.no_grad():
            for r in rs:
                assert len(tok.encode(r['prompt']).ids)+24<=m.config.context
                actual=answer(m,tok,r['prompt'],max_tokens=24)
                result.append(dict(r,actual=actual,correct=actual.casefold()==r['expected'].casefold()))
        summary={}
        for w in ('familiar','new','reasoning'):
            sub=[r for r in result if r['wording']==w];summary[w]=dict(total=len(sub),correct=sum(r['correct'] for r in sub))
            if w!='reasoning':
                summary[w]['by_position']={p:sum(r['correct'] for r in sub if r['position']==p) for p in (1,2,3)}
                summary[w]['all_orders_correct']=sum(all(r['correct'] for r in sub if r['scene']==i and r['question']==q) for i in range(24) for q in range(3))
        print(json.dumps(dict(arm=arm,summary=summary,caveat='Frozen checkpoint synthetic audit; new combinations and phrasing, three facts, narrow reasoning retention; not general language proficiency.')),flush=True)
        print(json.dumps(dict(arm=arm,examples=[r for r in result if not r['correct']][:6])),flush=True)
        (out/(arm+'.json')).write_text(json.dumps(dict(summary=summary,rows=result),indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
