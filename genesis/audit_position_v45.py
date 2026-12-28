"""Frozen V45 checkpoints: paired position-bias diagnostic, no inference labels."""
import sys,json,random,itertools,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer

def scenes():
    rng=random.Random(47019)
    names=['Luma Neri','Sori Beka','Reni Dalo','Tavi Mero','Nira Tolu','Gela Rami','Fanu Leki','Kori Mela']
    hobbies=['painting small boats','collecting old stamps','building model trains','growing purple flowers','reading mystery novels','carving wooden birds','making clay bowls','playing jazz piano']
    foods=['lemon baked fish','roasted purple carrots','warm lentil soup','fresh mango salad','grilled summer squash','herbed brown rice','sweet apple pie','toasted oat bread']
    pairs=list(itertools.product(range(8),range(8)));rng.shuffle(pairs)
    for i,(a,b) in enumerate(pairs[:36]):
        if i%2:
            facts=[f'The activity I choose in my free time is {hobbies[a]}.',f'The dish I would choose first is {foods[b]}.']
            questions=['What activity do I choose in my free time?','Which dish would I choose first?']
            expected=[f'You enjoy {hobbies[a]}.',f'Your favorite food is {foods[b]}.']
            values=[hobbies[a],foods[b]]
        else:
            facts=[f'The name on my personal card is {names[a]}.',f'The activity I choose in my free time is {hobbies[b]}.']
            questions=['What name is on my personal card?','What activity do I choose in my free time?']
            expected=[f'Your name is {names[a]}.',f'You enjoy {hobbies[b]}.']
            values=[names[a],hobbies[b]]
        yield i,facts,questions,expected,values

def prompts():
    for i,facts,questions,expected,values in scenes():
        for q in range(2):
            for reverse in (False,True):
                order=list(reversed(facts)) if reverse else facts
                p='Human: '+' '.join(order)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+questions[q]+'<query_end>\nGenesis:'
                yield dict(scene=i,question=q,reverse=reverse,answer_position=1 if q==int(reverse) else 2,prompt=p,expected=expected[q],value=values[q],other=values[1-q])

class Tests(unittest.TestCase):
    def test_pairs(self):
        rows=list(prompts());self.assertEqual(len(rows),144)
        self.assertEqual(len({r['prompt'] for r in rows}),144)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual(a['expected'],b['expected']);self.assertEqual({a['answer_position'],b['answer_position']},{1,2})
            self.assertIn(a['value'],a['prompt']);self.assertIn(b['other'],b['prompt'])

def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    for arm in ('control','sequence_rank'):
        ck=torch.load(next(root.rglob(arm+'_best.pt')),map_location='cpu',weights_only=True)
        model=SpanGateGenesis(Config(**ck['config']))
        model.boundary_id=ck['boundary_id'];model.end_question_id=ck['end_question_id']
        model.load_state_dict(ck['model']);model.eval()
        rows=[]
        with torch.no_grad():
            for row in prompts():
                assert len(tok.encode(row['prompt']).ids)+24<=model.config.context
                actual=answer(model,tok,row['prompt'],max_tokens=24)
                rows.append(dict(row,actual=actual,correct=actual.casefold()==row['expected'].casefold(),right_value=row['value'].casefold() in actual.casefold(),wrong_value=row['other'].casefold() in actual.casefold()))
        pairs=list(zip(rows[::2],rows[1::2]))
        summary=dict(arm=arm,total=len(rows),correct=sum(r['correct'] for r in rows),both=sum(a['correct'] and b['correct'] for a,b in pairs),pairs=len(pairs),changed=sum(a['actual']!=b['actual'] for a,b in pairs),wrong_value=sum(r['wrong_value'] for r in rows),by_position={str(p):dict(n=sum(r['answer_position']==p for r in rows),correct=sum(r['answer_position']==p and r['correct'] for r in rows)) for p in (1,2)},caveat='New synthetic fact combinations; familiar phrasing, fixed checkpoints. Order reversed without changing meaning. No training or promotion.')
        print(json.dumps(summary),flush=True)
        print(json.dumps(dict(arm=arm,examples=[r for r in rows if not r['correct']][:8])),flush=True)
        (out/(arm+'.json')).write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
