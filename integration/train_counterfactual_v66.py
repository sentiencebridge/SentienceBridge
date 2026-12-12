"""Matched packet-field augmentation vs original-packet training, no deployed authority."""
import json,sys,random,copy
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from train_packet_handoff_v35 import project,short_answer,batch
from cognitive_prompt_v3 import STATUS
from evaluate_dialogue_greedy import answer
def main(root,tokroot):
    torch.set_num_threads(2);root,tokroot=map(Path,(root,tokroot))
    ck=torch.load(next(root.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    rows=json.loads(next(root.rglob('handoff.json')).read_text())
    train=[r for r in rows if r['split']=='train32' and r['intent']=='assessment']
    replay=[r for r in rows if r['split']=='train32' and r['intent']!='assessment']
    held=[r for r in rows if r['split']=='test32' and r['intent']=='assessment']
    other=[r for r in rows if r['split']=='test32' and r['intent']!='assessment']
    assert not {r['root'] for r in train}&{r['root'] for r in held}
    test=list({r['root']:r for r in held}.values())
    labels=list(STATUS);candidates=['The claim is '+v+'.' for v in STATUS.values()]
    for arm in ('baseline','unlikelihood'):
        torch.manual_seed(6301);m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model'])
        rng=random.Random(6302);opt=torch.optim.AdamW(m.parameters(),lr=3e-5)
        for step in range(60):
            items=[]
            selected=rng.sample(train,8);replayed=rng.sample(replay,6)
            for ix,r in enumerate(selected[:8]):
                z=copy.deepcopy(r);k=rng.choice(labels);v=rng.randrange(8)
                if False:z['context']['assessment']=k
                items.append((project(z,'packet',v),short_answer(z)))
            for r in replayed[:4]:items.append((project(r,'packet',rng.randrange(8)),short_answer(r)))
            x,y=batch(items,tok,m.config.context);m.train();logp,base_loss=m(x,y)
            loss=base_loss
            if arm=='unlikelihood':
                # Penalize prior answer tokens not equal to current gold token, limited lookback.
                penalties=[]
                for lag in (1,2,3,4):
                    neg=y[:,:-lag];cur=y[:,lag:]
                    valid=(neg>=0)&(cur>=0)&(neg!=cur)
                    if valid.any():
                        p=logp[:,lag:,:].gather(-1,neg.clamp_min(0).unsqueeze(-1)).squeeze(-1).exp()
                        penalties.append(-torch.log1p(-p[valid].clamp(max=.99999)).mean())
                if penalties:loss=base_loss+.3*torch.stack(penalties).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
        m.eval()
        @torch.no_grad()
        def rank(r,v):
            p=project(r,'packet',v);ids=tok.encode(p).ids;scores=[]
            for a in candidates:
                full=tok.encode(p+' '+a+' <end>').ids
                assert full[:len(ids)]==ids and len(full)<=m.config.context
                lp,_=m(torch.tensor([full[:-1]]));vals=lp[0,len(ids)-1:,:].gather(-1,torch.tensor(full[len(ids):]).unsqueeze(-1)).squeeze(-1)
                scores.append((float(vals.sum()),a))
            scores.sort(reverse=True);return scores[0][1]
        by={k:dict(correct=0,total=0,paired=0) for k in labels};original=0
        for r in test:
            base=all(rank(r,v)==short_answer(r) for v in (8,10));original+=base
            for k in labels:
                z=copy.deepcopy(r);z['context']['assessment']=k
                good=all(rank(z,v)==short_answer(z) for v in (8,10));by[k]['correct']+=good;by[k]['paired']+=good and base;by[k]['total']+=1
        @torch.no_grad()
        def beam(p,width=3):
            ids=tok.encode(p).ids
            beams=[([],0.,False)]
            for _ in range(min(16,m.config.context-len(ids))):
                candidates=[]
                for seq,score,done in beams:
                    if done:candidates.append((seq,score,done));continue
                    logits,_=m(torch.tensor([ids+seq]))
                    lp=torch.log_softmax(logits[0,-1],dim=-1)
                    vals,idx=lp.topk(width)
                    for val,j in zip(vals.tolist(),idx.tolist()):
                        new=seq+[j];txt=tok.decode(new)
                        candidates.append((new,score+val,any(x in txt for x in ('<end>','\nHuman:','\nGenesis:'))))
                beams=sorted(candidates,key=lambda x:x[1]/max(1,len(x[0]))**.7,reverse=True)[:width]
                if all(x[2] for x in beams):break
            text=tok.decode(beams[0][0])
            return text.split('<end>',1)[0].split('\nHuman:',1)[0].split('\nGenesis:',1)[0].strip()
        greedy=0;greedy_total=0;beam_correct=0;samples=[];repeated=0
        for r in test:
            for v in (8,10):
                p=project(r,'packet',v);target=short_answer(r);g=answer(m,tok,p,max_tokens=min(16,m.config.context-len(tok.encode(p).ids)));z=g
                toks=tok.encode(g).ids;tri=[tuple(toks[j:j+3]) for j in range(max(0,len(toks)-2))];repeated+=len(tri)!=len(set(tri))
                greedy+=g.casefold()==target.casefold();beam_correct+=z.casefold()==target.casefold();greedy_total+=1
                if len(samples)<6:samples.append(dict(expected=target,greedy=g,beam=z))
        retain=0
        for r in other[::3]:
            p=project(r,'packet',8);retain+=answer(m,tok,p,max_tokens=min(32,m.config.context-len(tok.encode(p).ids))).casefold()==short_answer(r).casefold()
        print(json.dumps(dict(protocol='integration-v66',arm=arm,by_label=by,original_correct=original,original_total=len(test),samples=samples,repeated_trigram_answers=repeated,greedy_assessment_correct=greedy,greedy_assessment_total=greedy_total,other_intent_correct=retain,other_intent_total=len(other[::3]),qualified=False,operational_accepted=0,caveat='Packet-field fidelity only; interventions may contradict evidence. Same training roots and updates, historical held roots, two held paraphrases must both be correct, all distinct held assessment roots, systematic other-intent subsample; matched training batches, local token-level unlikelihood penalty on recent non-gold answer tokens vs baseline; unconstrained greedy 16-token cap. No independent reasoning, deployment or saved checkpoint.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
