"""Frozen V23 retention audit; original language tasks, no optimization."""
import itertools,json,random,sys,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_cognitive_v4 import reasoning,format_prompt
from cognitive_prompt_v4 import load_short,project,content_match,overstatement
from dialogue_v40 import episodes as continuation_episodes
from dialogue_v37 import rows_for_scene

def reasoning_rows():
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    random.Random(2201).shuffle(pool)
    rng=random.Random(42119)
    return pool[900:1000],[reasoning(rng,pool[900:1000]) for _ in range(80)]
class Tests(unittest.TestCase):
    def test_fixed_rows(self):
        names,a=reasoning_rows();self.assertEqual(len(names),100);self.assertEqual(len(a),80);self.assertEqual(a,reasoning_rows()[1])

@torch.no_grad()
def main(base,adapted,corpus,out):
    torch.set_num_threads(2)
    base,adapted,corpus,out=map(Path,(base,adapted,corpus,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(base.rglob('tokenizer.json'))))
    original=torch.load(next(base.rglob('observed_feedback_model.pt')),map_location='cpu',weights_only=True)
    frozen=torch.load(next(adapted.rglob('frozen_semantic.pt')),map_location='cpu',weights_only=True)
    tuned=torch.load(next(adapted.rglob('tuned_semantic.pt')),map_location='cpu',weights_only=True)
    assert original['model'].keys()==frozen['model'].keys()==tuned['model'].keys()
    assert all(torch.equal(v,frozen['model'][k]) for k,v in original['model'].items())
    changed=[k for k,v in original['model'].items() if not torch.equal(v,tuned['model'][k])]
    assert changed
    names,reason=reasoning_rows()
    dialogue=[r for ep in continuation_episodes(names,'test',4016,20) for r in rows_for_scene(ep)]
    data=load_short(corpus,'test')
    rng=random.Random(260031);selected=[]
    for intent in sorted({r['intent'] for r in data}):
        candidates=[r for r in data if r['intent']==intent]
        selected.extend(rng.sample(candidates,min(32,len(candidates))))
    for tag,ck in [('original',original),('tuned',tuned)]:
        m=SpanGateGenesis(Config(**ck['config']))
        m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
        rows=[]
        for suite,items in [('reasoning',reason),('dialogue',dialogue)]:
            for r in items:
                p=format_prompt(r['prompt']);cap=min(32,m.config.context-len(tok.encode(p).ids));assert cap>0
                actual=answer(m,tok,p,max_tokens=cap)
                rows.append(dict(suite=suite,prompt=p,expected=r['expected'],actual=actual,correct=actual.casefold()==r['expected'].casefold()))
        for r in selected:
            p=project(r,'evidence',0);cap=min(32,m.config.context-len(tok.encode(p).ids));assert cap>0
            actual=answer(m,tok,p,max_tokens=cap)
            rows.append(dict(suite='cognitive_'+r['intent'],prompt=p,expected=r['answer'],actual=actual,correct=actual.casefold()==r['answer'].casefold(),content=content_match(r,actual),overstatement=overstatement(r,actual)))
        summary={}
        for suite in sorted({r['suite'] for r in rows}):
            rs=[r for r in rows if r['suite']==suite]
            summary[suite]=dict(total=len(rs),exact=sum(r['correct'] for r in rs),content=sum(r.get('content',r['correct']) for r in rs),overstatement=sum(r.get('overstatement',False) for r in rs))
        print(json.dumps(dict(arm=tag,summary=summary,examples=[r for r in rows if not r['correct']][:4])),flush=True)
        (out/(tag+'.json')).write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
    print(json.dumps(dict(protocol='semantic-retention-v1',unchanged_frozen=True,changed_parameter_tensors=len(changed),caveat='Frozen V23 semantic adaptation compared against original observed-feedback backbone. Narrow legacy synthetic language and reasoning tasks; not a general-language or story-retention evaluation. No training.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
