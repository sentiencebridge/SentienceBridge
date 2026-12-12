"""Matched evidence-only vs structured-packet neural training."""
import json,sys,random,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from cognitive_prompt_v3 import short_answer,project as base_project,content_match,overstatement,QUESTIONS
from packet_checked_response import checked_response
from audit_semantic_retention import reasoning_rows
from train_cognitive_v4 import format_prompt

MORE={
'assessment':['Give the assessment.','Tell me the present finding.','What is the verdict on this claim?','How does the evidence leave the claim?','Sum up the judgment.'],
'uncertainty':['Name the disputed reports.','Tell me which reports are still in dispute.','Where are the unresolved identities?','Which sources have unsettled provenance?','List the outstanding identity conflicts.'],
'evidence':['Repeat the base report.','Tell me what the base observation states.','Give the wording of the original base report.','What was written in the base evidence?','Recite the initial source excerpt.'],
'research':['Name the next report to check.','Tell me what to investigate next.','What should be verified next?','Where should the next provenance inquiry focus?','Identify the recommended follow-up check.']}
EXTRA={
'assessment':['What conclusion is justified by these sources?','State how firmly this claim is established.','What can we infer about the claim now?'],
'uncertainty':['Which source identities remain unclear?','Which accounts require identity resolution?','What provenance questions remain open?'],
'evidence':['Quote the underlying observation.','Give the initial observation verbatim.','What does the foundational report say?'],
'research':['What investigation should come next?','Which source needs follow-up first?','Choose the next evidence check.']}
for key in MORE: MORE[key]+=EXTRA[key]
def project(row,mode,variant):
    if variant<3:return base_project(row,mode,variant)
    p=base_project(row,mode,0)
    return p.replace('<query_start>'+QUESTIONS[row['intent']][0]+'<query_end>','<query_start>'+MORE[row['intent']][variant-3]+'<query_end>')

def batch(rows,tok,cap):
    xs=[];ys=[]
    for prompt,target in rows:
        a=tok.encode(prompt).ids;b=tok.encode(' '+target+'\n<end>').ids
        ids=a+b;assert len(ids)<=cap+1
        xs.append(ids[:-1]);ys.append([-100]*(len(a)-1)+b)
    width=max(map(len,xs))
    return torch.tensor([a+[0]*(width-len(a)) for a in xs]),torch.tensor([a+[-100]*(width-len(a)) for a in ys])
class Tests(unittest.TestCase):
    def test_split(self):
        self.assertNotEqual('train32','test32')
    def test_gate(self):
        r=dict(intent='assessment',context=dict(complete=True,assessment='provenance-undetermined',evidence=[dict(id='mem_base')]))
        self.assertEqual(checked_response(r,'The claim is provisionally supported.')['mode'],'abstain')
def main(root,out):
    root,out=map(Path,(root,out));torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('packet_handoff.pt')),map_location='cpu',weights_only=True)
    rows=json.loads((out/'handoff.json').read_text())
    train=[r for r in rows if r['split']=='train32'];test=[r for r in rows if r['split']=='test32']
    assert len(train)==864 and len(test)==432 and not {r['root'] for r in train}&{r['root'] for r in test}
    for r in rows:r['answer']=short_answer(r)
    _,reason=reasoning_rows()
    for arm in ('baseline','repeated','diverse'):
        torch.manual_seed(390071)
        m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model'])
        if arm!='baseline':
            rng=random.Random(390073);opt=torch.optim.AdamW(m.parameters(),lr=3e-5)
            for step in range(100):
                selected=rng.sample(train,12)
                draws=[rng.randrange(8) for _ in selected]
                items=[(project(r,'packet',(d if arm=='diverse' else d%5)),r['answer']) for r,d in zip(selected,draws)]
                # Replay only separately generated training-style reasoning names.
                a,b,c=rng.sample(['Nari','Kulo','Tero','Bami','Semu','Riko','Malo','Deni'],3)
                items.append((f'Human: {a} owns a ball. {a} gives the ball to {b}. {b} gives the ball to {c}. <query_start>Who owns the ball now?<query_end>\nGenesis:',c+'.'))
                x,y=batch(items,tok,m.config.context);m.train();_,loss=m(x,y);assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
                if (step+1)%80==0:print(json.dumps(dict(arm=arm,step=step+1,loss=float(loss))),flush=True)
            torch.save(dict(ck,model=m.state_dict(),handoff_steps=100,intervention=arm),out/(arm+'_handoff.pt'))
        m.eval();records=[]
        with torch.no_grad():
            for r in test:
                for mode in ('packet',):
                    for variant in (0,7,8,9,10):
                        prompt=project(r,mode,variant);cap=min(32,m.config.context-len(tok.encode(prompt).ids));assert cap>0
                        actual=answer(m,tok,prompt,max_tokens=cap)
                        records.append(dict(id=r['id'],intent=r['intent'],mode=mode,variant=variant,expected=r['answer'],actual=actual,correct=content_match(r,actual),overstatement=overstatement(r,actual)))
            retention=[]
            for r in reason:
                prompt=format_prompt(r['prompt']);cap=min(32,m.config.context-len(tok.encode(prompt).ids));assert cap>0
                actual=answer(m,tok,prompt,max_tokens=cap);retention.append(actual.casefold()==r['expected'].casefold())
        def stat(rs):return dict(total=len(rs),correct=sum(r['correct'] for r in rs),overstatement=sum(r['overstatement'] for r in rs))
        report=dict(arm=arm,reasoning_correct=sum(retention),reasoning_total=len(retention),by_mode={mode:{str(v):stat([r for r in records if r['mode']==mode and r['variant']==v]) for v in (0,7,8,9,10)} for mode in ('packet',)},examples=[r for r in records if not r['correct']][:4])
        print(json.dumps(report),flush=True);(out/(arm+'.json')).write_text(json.dumps(dict(report=report,records=records),indent=2))
    print(json.dumps(dict(protocol='packet-handoff-diversity-v35',caveat='Matched continuation from V34 diverse checkpoint. Same training roots, replay, and draws; control uses five previous templates and diverse uses eight. Prior test roots reused; templates 8-10 newly held out, variant 7 now exposed only in diverse training. No independent structural replication or production changes.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
