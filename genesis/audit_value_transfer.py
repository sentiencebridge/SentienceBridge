"""Frozen evidence selection audit: counterfactual changes, not attention alone."""
import json,sys,random,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_supporting_fact import support_indices

VALUES=[
 ['Dori Maku','Pelu Rami','Vanu Jeko','Nemi Zaru','Kalo Feni','Lero Baku','Tavi Nolu','Rumi Seko'],
 ['repairing brass clocks','painting mountain trails','weaving silk scarves','collecting green shells','making clay pots','growing purple flowers','playing classical violin','restoring leather bags'],
 ['baked garlic trout','roasted purple carrots','fresh mango salad','spicy tomato soup','grilled herb turkey','sweet apple tart','toasted oat bread','steamed white rice']]
FACTS=['People who meet me learn that my name is {}.','When there is time to spare I take pleasure in {}.','If I can pick any meal I settle on {}.']
QUESTIONS=['What name do people know me by?','What do I like doing in my spare time?','What would I select to eat?']
def make_rows():
    rng=random.Random(270031);rows=[]
    for scene in range(24):
        v=[rng.choice(a) for a in VALUES]
        order=list(range(3));rng.shuffle(order)
        for q in range(3):
            d=(q+1)%3
            alternative=[rng.choice([x for x in a if x!=v[i]]) for i,a in enumerate(VALUES)]
            for kind in ('base','relevant_change','distractor_change','support_only'):
                w=v[:]
                if kind=='relevant_change':w[q]=alternative[q]
                if kind=='distractor_change':w[d]=alternative[d]
                facts=[FACTS[i].format(w[i]) for i in range(3)]
                p='Human: '+' '.join(facts[i] for i in (order if kind!='support_only' else [q]))+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+QUESTIONS[q]+'<query_end>\nGenesis:'
                expected=[f'Your name is {w[0]}.',f'You enjoy {w[1]}.',f'Your favorite food is {w[2]}.'][q]
                rows.append(dict(scene=scene,question=q,kind=kind,prompt=p,expected=expected,support=facts[q],value=w[q],other=[w[i] for i in range(3) if i!=q]))
    return rows
class Tests(unittest.TestCase):
    def test_pairs(self):
        rows=make_rows();self.assertEqual(len(rows),288)
        for i in range(0,len(rows),4):
            a,b,c,d=rows[i:i+4]
            self.assertNotEqual(a['expected'],b['expected']);self.assertEqual(a['expected'],c['expected']);self.assertEqual(a['expected'],d['expected'])
            self.assertEqual(a['support'],c['support']);self.assertNotEqual(a['support'],b['support'])
            self.assertTrue(all(r['prompt'].count(r['support'])==1 for r in (a,b,c,d)))
@torch.no_grad()
def main(root,out):
    torch.set_num_threads(2);root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    rows=make_rows()
    for tag in ('control','value_alignment'):
        ck=torch.load(next(root.rglob(tag+'_alignment.pt')),map_location='cpu',weights_only=True)
        m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
        scored=[]
        for r in rows:
            enc=tok.encode(r['prompt']);idx=support_indices(r['prompt'],r['support'],enc.offsets)
            assert idx and len(enc.ids)+24<=m.config.context
            marker=enc.ids.index(m.end_question_id)
            assert max(idx)<marker
            m(torch.tensor([enc.ids]))
            mass=float(m.evidence_attention[0,marker,idx].exp().sum())
            assert 0<=mass<=1.00001
            actual=answer(m,tok,r['prompt'],max_tokens=24)
            scored.append(dict(r,actual=actual,correct=actual.casefold()==r['expected'].casefold(),attention=mass,value_present=r['value'].casefold() in actual.casefold(),distractor_present=any(v.casefold() in actual.casefold() for v in r['other'])))
        summary={}
        for kind in ('base','relevant_change','distractor_change','support_only'):
            rs=[r for r in scored if r['kind']==kind]
            summary[kind]=dict(total=len(rs),correct=sum(r['correct'] for r in rs),mean_attention=sum(r['attention'] for r in rs)/len(rs),value_present=sum(r['value_present'] for r in rs),value_present_but_wrong=sum(r['value_present'] and not r['correct'] for r in rs),distractor_present=sum(r['distractor_present'] for r in rs))
        pairs=[scored[i:i+4] for i in range(0,len(scored),4)]
        summary['paired']=dict(total=len(pairs),both_relevant=sum(a['correct'] and b['correct'] for a,b,c,d in pairs),both_distractor=sum(a['correct'] and c['correct'] for a,b,c,d in pairs),all_three=sum(a['correct'] and b['correct'] and c['correct'] for a,b,c,d in pairs),distractor_invariance=sum(a['actual']==c['actual'] for a,b,c,d in pairs),support_only_recovery=sum(not a['correct'] and d['correct'] for a,b,c,d in pairs))
        print(json.dumps(dict(arm=tag,summary=summary,examples=[r for r in scored if not r['correct']][:4])),flush=True)
        (out/(tag+'_audit.json')).write_text(json.dumps(dict(summary=summary,rows=scored),indent=2))
    print(json.dumps(dict(protocol='genesis-value-transfer-v1',caveat='Frozen matched value-alignment checkpoints, fresh synthetic values and wording, no training. Value substring presence is a diagnostic, not an exact-answer substitute. Attention mass at end-of-question token is diagnostic, not causal attribution. Paired content changes test behavioral dependence, with support-only prompts changing context length. No broad language competence claim.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
