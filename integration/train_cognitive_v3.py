"""V3 short-answer curriculum from verified V42 control checkpoint."""
import itertools,json,random,sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from dialogue_v37 import episodes as grounding_episodes, rows_for_scene
from dialogue_v40 import episodes as continuation_episodes, continuation_terms
from dialogue_v39 import evaluate_complete
from evaluate_dialogue_greedy import answer
from cognitive_prompt_v3 import load_short,project,content_match,overstatement,encode,changed_packet

def format_prompt(p):
    body,suffix=p.rsplit('\nGenesis:',1)
    if '\nHuman: ' in body:split=body.rfind('\nHuman: ')+len('\nHuman: ')
    else:split=body.rfind('. ')+2
    if split<2:split=len('Human: ')
    return body[:split]+'<query_start>'+body[split:]+'<query_end>\nGenesis:'+suffix

def reasoning(rng,names):
    a,b,c,d,e=rng.sample(names,5);o=rng.choice(['book','cup','hat','kite','lamp','bag','ball','chair'])
    k=rng.randrange(4)
    if k==0:
        p=f'{a} owns a {o}. {a} gives the {o} to {b}. {b} gives the {o} to {c}. Who owns the {o} now?';v=c
    elif k==1:
        p=f'The {o} is in {a}. The {o} moves from {a} to {b}. {c} is now the location of the {o}. Where is the {o} now?';v=c
    elif k==2:
        p=f'The {o} was made by {a}. The record for the {o} is corrected: it was made by {b}. Who made the {o}?';v=b
    else:
        p=f'{a} owns a {o}. {a} gives the {o} to {b}. {b} returns the {o} to {a}. Who owns the {o} now?';v=a
    return {'prompt':'Human: '+p+'\nGenesis:','expected':v+'.'}

def batch(tok,rows,context):
    pairs=[encode(tok,p,a,context) for p,a in rows]
    n=max(len(x) for x,y in pairs)
    return torch.tensor([x+[0]*(n-len(x)) for x,y in pairs]),torch.tensor([y+[-100]*(n-len(y)) for x,y in pairs])

@torch.no_grad()
def evaluate(m,tok,rows,mode,tag,step,phase,out,variant=0):
    m.eval();records=[]
    for r in rows:
        p=project(r,mode,variant)
        cap=min(32,m.config.context-len(tok.encode(p).ids))
        assert cap>=len(tok.encode(' '+r['answer']+'\n<end>').ids)
        got=answer(m,tok,p,max_tokens=cap)
        records.append(dict(id=r['id'],intent=r['intent'],assessment=r['context']['assessment'],
            expected=r['answer'],actual=got,exact=got.casefold()==r['answer'].casefold(),
            content=content_match(r,got),overstatement=overstatement(r,got)))
    def metrics(rs):
        return dict(total=len(rs),exact=sum(r['exact'] for r in rs),content=sum(r['content'] for r in rs),overstatement=sum(r['overstatement'] for r in rs))
    report=dict(model=tag,step=step,phase=phase,projection=mode,question_variant=variant,cognitive=metrics(records),
        by_intent={k:metrics([r for r in records if r['intent']==k]) for k in sorted({r['intent'] for r in records})},
        by_assessment={k:metrics([r for r in records if r['assessment']==k]) for k in sorted({r['assessment'] for r in records})})
    if phase=='test':
        report['samples']=[next(r for r in records if r['intent']==k) for k in sorted({r['intent'] for r in records})]
    (out/f'{tag}_{phase}_{step}_{mode}_{variant}.json').write_text(json.dumps(dict(report,records=records),indent=2))
    print(json.dumps(report),flush=True)
    return report['cognitive']['content']/len(records)

@torch.no_grad()
def retention(m,tok,names,tag,step,out,phase,stories):
    m.eval();rng=random.Random(42119)
    rows=[reasoning(rng,names) for _ in range(80)]
    got=[answer(m,tok,format_prompt(r['prompt']),max_tokens=24) for r in rows]
    correct=sum(g.casefold()==r['expected'].casefold() for g,r in zip(got,rows))
    d=evaluate_complete(m,tok,format_prompt,continuation_episodes(names,'test',4016,20),
                         tag+'_retention',step,out,phase)
    starts=random.Random(42120).sample(range(len(stories)-97),16)
    x=torch.stack([stories[i:i+96] for i in starts]);y=torch.stack([stories[i+1:i+97] for i in starts])
    _,loss=m(x,y)
    report=dict(model=tag,step=step,phase=phase,retention=dict(reasoning_correct=correct,reasoning_total=len(rows),
          dialogue_correct=d['correct'],dialogue_total=d['total'],complete_values=d['complete'],value_total=d['value_total'],
          story_loss=float(loss)))
    print(json.dumps(report),flush=True)
    return .7*correct/len(rows)+.3*d['correct']/d['total']

def main(checkpoint,corpus,stories,out):
    torch.set_num_threads(2)
    checkpoint,corpus,stories,out=map(Path,(checkpoint,corpus,stories,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(checkpoint.rglob('tokenizer.json'))))
    ck=torch.load(next(checkpoint.rglob('control_best.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    assert tok.get_vocab_size()==cfg.vocab_size
    assert tok.token_to_id('<query_start>')==ck['boundary_id'] and tok.token_to_id('<query_end>')==ck['end_question_id']
    data={k:load_short(corpus,k) for k in ('train','validation','test')}
    subjects={k:{r['context']['claim']['subject'] for r in v} for k,v in data.items()}
    assert not subjects['train']&subjects['validation'] and not subjects['train']&subjects['test'] and not subjects['validation']&subjects['test']
    for split,rows in data.items():
        for mode in ('evidence','packet'):
            lengths=[]
            for r in rows:
                p=max((project(r,mode,v) for v in range(3)),key=lambda t:len(tok.encode(t).ids))
                prompt_len=len(tok.encode(p).ids)
                answer_len=len(tok.encode(' '+r['answer']+'\n<end>').ids)
                encode(tok,p,r['answer'],cfg.context)
                assert answer_len<=min(32,cfg.context-prompt_len), (r['id'],mode,prompt_len,answer_len)
                lengths.append((prompt_len,answer_len))
            print(json.dumps(dict(phase='preflight',split=split,projection=mode,rows=len(rows),
                max_prompt=max(p for p,a in lengths),max_answer=max(a for p,a in lengths),
                max_training_tokens=max(p+a-1 for p,a in lengths),
                context=cfg.context)),flush=True)
    # Fixed, stratified validation subset; full held-out test evaluated once.
    valid=[]
    for intent in sorted({r['intent'] for r in data['validation']}):
        candidates=[r for r in data['validation'] if r['intent']==intent]
        valid+=random.Random(4211).sample(candidates,min(24,len(candidates)))
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    random.Random(2201).shuffle(pool);train_names=pool[:700];test_names=pool[900:1000]
    story={k:torch.tensor(tok.encode((stories/(k+'.txt')).read_text()).ids,dtype=torch.long) for k in ('train','validation')}
    tok.save(str(out/'tokenizer.json'))
    def restore():
        m=SpanGateGenesis(cfg);m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);return m
    m=restore()
    for mode in ('evidence','packet'):evaluate(m,tok,data['test'],mode,'v42_baseline',0,'test',out)
    retention(m,tok,test_names,'v42_baseline',0,out,'test',story['validation'])
    for mode in ('evidence','packet'):
        torch.manual_seed(4201);m=restore();opt=torch.optim.AdamW(m.parameters(),lr=5e-5)
        sampler=random.Random(4202);reason_rng=random.Random(4203);replay_rng=random.Random(4204);story_rng=random.Random(4205)
        replay=continuation_episodes(train_names,'train',4206,180)
        best=-1;best_step=0
        for step in range(1,1001):
            chosen=sampler.sample(data['train'],8)
            cognitive=[(project(r,mode,sampler.randrange(2)),r['answer']) for r in chosen]
            reason=[reasoning(reason_rng,train_names) for _ in range(4)]
            replay_rows=rows_for_scene(replay_rng.choice(replay))
            rows=cognitive+[(format_prompt(r['prompt']),r['expected']) for r in reason+replay_rows]
            m.train();x,y=batch(tok,rows,cfg.context);_,loss=m(x,y)
            aux=[]
            for i,r in enumerate(replay_rows,len(cognitive)+len(reason)):
                if 'ground_fact' in r:aux.extend(continuation_terms(m,r,tok,format_prompt,i,y)[0])
            if aux:loss=loss+.5*torch.stack(aux).mean()
            if step%2==0:
                seq=story['train'];starts=[story_rng.randrange(len(seq)-97) for _ in range(2)]
                sx=torch.stack([seq[i:i+96] for i in starts]);sy=torch.stack([seq[i+1:i+97] for i in starts]);_,sl=m(sx,sy);loss=loss+.5*sl
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
            if step%250==0:
                # Held-out language validation, fixed matched replay diagnostic.
                score=.5*evaluate(m,tok,valid,mode,mode,step,'validation',out,0)+.5*evaluate(m,tok,valid,mode,mode,step,'validation',out,1)
                ret=retention(m,tok,pool[700:760],mode,step,out,'validation',story['validation'])
                combined=.65*score+.35*ret
                print(json.dumps(dict(model=mode,step=step,selection_score=combined)),flush=True)
                state=dict(model=m.state_dict(),config=vars(cfg),steps=step,source_steps=ck['steps'],
                           architecture='span_gate',boundary_id=ck['boundary_id'],end_question_id=ck['end_question_id'],projection=mode)
                torch.save(state,out/f'{mode}_{step}.pt')
                if combined>best:best=combined;best_step=step;torch.save(state,out/f'{mode}_best.pt')
        m.load_state_dict(torch.load(out/f'{mode}_best.pt',map_location='cpu',weights_only=True)['model'])
        print(json.dumps(dict(model=mode,selected_step=best_step,validation_macro=best)),flush=True)
        evaluate(m,tok,data['test'],mode,mode,best_step,'test',out)
        # Cross-projection ablation: does packet-trained model depend on packet?
        evaluate(m,tok,data['test'],'packet' if mode=='evidence' else 'evidence',mode+'_cross',best_step,'test',out)
        evaluate(m,tok,data['test'],mode,mode+'_unseen_question',best_step,'test',out,2)
        if mode=='packet':
            changed=[changed_packet(r) for r in data['test'] if r['intent']=='assessment']
            evaluate(m,tok,changed,mode,mode+'_changed_packet',best_step,'test',out)
        retention(m,tok,test_names,mode,best_step,out,'test',story['validation'])

if __name__=='__main__':main(*sys.argv[1:])
