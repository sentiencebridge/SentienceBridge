"""Supervised correction from training-only packet feedback. No autonomous update."""
import json,sys,random
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_packet_handoff_v35 import batch,project,short_answer
from packet_checked_response import checked_response
from audit_semantic_retention import reasoning_rows
from train_cognitive_v4 import format_prompt
def main(root,tokroot,out):
    root,tokroot,out=map(Path,(root,tokroot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ck=torch.load(next(root.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    rows=json.loads(next(root.rglob('handoff.json')).read_text())
    train=[r for r in rows if r['split']=='train32'];test=[r for r in rows if r['split']=='test32']
    assert not {r['root'] for r in train}&{r['root'] for r in test}
    def model():
      torch.manual_seed(4810);m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval();return m
    def gen(m,p):
      cap=min(32,m.config.context-len(tok.encode(p).ids));assert cap>0
      return answer(m,tok,p,max_tokens=cap)
    rng=random.Random(4811);teacher=model()
    pool=[]
    for r in rng.sample(train,128):
      p=project(r,'packet',7);target=short_answer(r);actual=gen(teacher,p)
      feedback=checked_response(r,actual,True)
      assert feedback['answer'] is not None
      pool.append((p,target,feedback['mode']=='symbolic',r['intent']))
    errors=[(p,t) for p,t,e,k in pool if e];allrows=[(p,t) for p,t,e,k in pool]
    successes=[(p,t) for p,t,e,k in pool if not e];assert errors and successes
    groups={k:[(p,t) for p,t,e,i in pool if i==k] for k in ('assessment','uncertainty','evidence','research')}
    assert all(groups.values())
    statuses={}
    for r in train:
      if r['intent']=='assessment':statuses.setdefault(r['context']['assessment'],[]).append((project(r,'packet',7),short_answer(r)))
    assert len(statuses)>1
    held=[(project(r,'packet',v),short_answer(r),r['intent'],r['context']['assessment']) for r in rng.sample(test,64) for v in (8,10)]
    _,reason=reasoning_rows()
    for arm in ('baseline','uniform','status_balanced'):
      m=model()
      if arm!='baseline':
        opt=torch.optim.AdamW(m.parameters(),lr=1e-5);rr=random.Random(4812)
        for step in range(60):
          # Same number of training rows and replay examples. Sampling with replacement.
          items=rr.choices(allrows,k=8)
          if arm=='status_balanced':items=items[:4]+[rr.choice(statuses[rr.choice(sorted(statuses))]) for _ in range(4)]
          a,b,c=rr.sample(['Nari','Kulo','Tero','Bami','Semu','Riko','Malo','Deni'],3)
          items.append((f'Human: {a} owns a ball. {a} gives the ball to {b}. {b} gives the ball to {c}. <query_start>Who owns the ball now?<query_end>\nGenesis:',c+'.'))
          x,y=batch(items,tok,m.config.context);m.train();_,loss=m(x,y);assert torch.isfinite(loss)
          opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
        torch.save(dict(ck,model=m.state_dict(),experiment=arm),out/(arm+'.pt'))
      m.eval();records=[]
      for p,t,k,s in held:
        a=gen(m,p);records.append(dict(intent=k,status=s,expected=t,actual=a,correct=a.casefold()==t.casefold()))
      retention=sum(gen(m,format_prompt(r['prompt'])).casefold()==r['expected'].casefold() for r in reason)
      print(json.dumps(dict(arm=arm,correct=sum(r['correct'] for r in records),total=len(records),retention=retention,retention_total=len(reason),assessment_by_status={s:dict(total=sum(r['intent']=='assessment' and r['status']==s for r in records),correct=sum(r['intent']=='assessment' and r['status']==s and r['correct'] for r in records)) for s in statuses},by_intent={k:sum(r['correct'] for r in records if r['intent']==k) for k in set(r['intent'] for r in records)})),flush=True)
      (out/(arm+'.json')).write_text(json.dumps(records))
    print(json.dumps(dict(protocol='integration-status-v51',training_pool=len(pool),errors=len(errors),caveat='Half uniform replay, half assessment examples balanced across training-only status classes; intervention has access to additional training roots; matched steps and batch size, not matched tokens. Packet-derived teacher labels on training roots only. Same held-out roots historically inspected, new sampled subset. Supervised one-way weight update, not reciprocal or autonomous learning. No promotion.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
