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
 ['Boru Tavi','Kemi Daro','Lanu Peki','Miro Zalu','Nari Veko','Renu Javi','Sato Lemi','Vori Kanu'],
 ['restoring old radios','painting forest scenes','weaving cotton rugs','collecting river stones','making wooden bowls','growing pink orchids','playing jazz piano','repairing garden tools'],
 ['baked herb chicken','roasted yellow squash','fresh apple salad','spicy lentil stew','grilled white fish','sweet berry pie','toasted wheat bread','steamed green beans']]
FACTS=['I am usually introduced under the name {}.','One way I spend my leisure time is {}.','The thing I most like to eat is {}.']
QUESTIONS=['Which name belongs to me?','How do I spend my time when free?','Which food would I choose over others?']
def make_rows():
    rng=random.Random(230031);rows=[]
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
    for tag in ('control','evidence'):
        ck=torch.load(next(root.rglob(tag+'_evidence.pt')),map_location='cpu',weights_only=True)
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
            scored.append(dict(r,actual=actual,correct=actual.casefold()==r['expected'].casefold(),attention=mass))
        summary={}
        for kind in ('base','relevant_change','distractor_change','support_only'):
            rs=[r for r in scored if r['kind']==kind]
            summary[kind]=dict(total=len(rs),correct=sum(r['correct'] for r in rs),mean_attention=sum(r['attention'] for r in rs)/len(rs))
        pairs=[scored[i:i+4] for i in range(0,len(scored),4)]
        summary['paired']=dict(total=len(pairs),both_relevant=sum(a['correct'] and b['correct'] for a,b,c,d in pairs),both_distractor=sum(a['correct'] and c['correct'] for a,b,c,d in pairs),all_three=sum(a['correct'] and b['correct'] and c['correct'] for a,b,c,d in pairs),distractor_invariance=sum(a['actual']==c['actual'] for a,b,c,d in pairs),support_only_recovery=sum(not a['correct'] and d['correct'] for a,b,c,d in pairs))
        print(json.dumps(dict(arm=tag,summary=summary,examples=[r for r in scored if not r['correct']][:4])),flush=True)
        (out/(tag+'_audit.json')).write_text(json.dumps(dict(summary=summary,rows=scored),indent=2))
    print(json.dumps(dict(protocol='genesis-counterfactual-evidence-v1',caveat='Frozen checkpoints, fresh synthetic values and wording, no training. Attention mass at end-of-question token is diagnostic, not causal attribution. Paired content changes test behavioral dependence, with support-only prompts changing context length. No broad language competence claim.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
