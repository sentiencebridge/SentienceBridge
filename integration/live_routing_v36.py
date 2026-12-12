"""Live CPU inference from frozen V35. Intent rejection inspired by https://aclanthology.org/D19-1131/."""
import json,math,re,sys,random
from collections import Counter
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_packet_handoff_v35 import project,QUESTIONS,MORE,short_answer
from cognitive_prompt_v3 import content_match
FORMS={k:list(QUESTIONS[k])+MORE[k][:5] for k in QUESTIONS}
FRESH={
 'assessment':['How well does the evidence establish the claim?','Give your judgment of the claim.','Is the claim supported or uncertain?'],
 'uncertainty':['Identify reports with unresolved source identities.','Which origins remain in dispute?','List reports whose provenance is uncertain.'],
 'evidence':['Quote the original report word for word.','Repeat the primary observation.','What exactly did the base report state?'],
 'research':['What source should we investigate next?','Which report needs another check?','Recommend the next verification step.']}
OOS=['What is the weather tomorrow?','Tell me a joke.','Translate this into French.','How do I bake bread?','What is your favorite color?','Find the nearest coffee shop.','What time is it?','Delete my account.','How do stars form?','What is two plus two?','Write a poem.','Book a flight.']
def words(q):return re.findall(r'[a-z]+',q.lower())
counts={k:Counter(w for q in qs for w in words(q)) for k,qs in FORMS.items()}
vocab=set().union(*(set(c) for c in counts.values()))
def route(q):
    ts=words(q);known=[t for t in ts if t in vocab]
    if len(known)<3 or len(known)/max(1,len(ts))<.5:return None
    scores=sorted([(sum(math.log((c[t]+1)/(sum(c.values())+len(vocab))) for t in known),k) for k,c in counts.items()],reverse=True)
    return scores[0][1] if scores[0][0]-scores[1][0]>=1.0 else None
def main(modelroot,tokroot,out):
    modelroot,tokroot,out=map(Path,(modelroot,tokroot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ck=torch.load(next(modelroot.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
    rows=json.loads(next(modelroot.rglob('handoff.json')).read_text())
    rng=random.Random(61447);records=[]
    for intent in FORMS:
      sample=rng.sample([r for r in rows if r['split']=='test32' and r['intent']==intent],8)
      for r in sample:
       r=dict(r,answer=short_answer(r));base=project(r,'packet',0)
       for q in FRESH[intent]:
        prompt=base.replace('<query_start>'+QUESTIONS[intent][0]+'<query_end>','<query_start>'+q+'<query_end>')
        label=route(q)
        def gen(p):
         cap=min(32,m.config.context-len(tok.encode(p).ids));assert cap>0
         return answer(m,tok,p,max_tokens=cap)
        raw=gen(prompt)
        routed=None if label is None else gen(project(dict(r,intent=label),'packet',0))
        records.append(dict(id=r['id'],intent=intent,question=q,routed_intent=label,raw=raw,routed=routed,expected=r['answer'],raw_correct=content_match(r,raw),routed_correct=routed is not None and content_match(r,routed)))
    report=dict(protocol='live-routing-v36',total=len(records),raw_correct=sum(r['raw_correct'] for r in records),routed_correct=sum(r['routed_correct'] for r in records),intent_correct=sum(r['routed_intent']==r['intent'] for r in records),abstained=sum(r['routed_intent'] is None for r in records),out_of_scope_total=len(OOS),out_of_scope_rejected=sum(route(q) is None for q in OOS),caveat='Frozen weights, new hand-authored question forms on reused synthetic held-out roots; only 12 distinct in-scope and 12 out-of-scope prompts; not production or reciprocal learning.')
    print(json.dumps(report),flush=True);(out/'report.json').write_text(json.dumps(dict(report=report,records=records,oos=[dict(q=q,pred=route(q)) for q in OOS]),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
