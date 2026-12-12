"""Matched packet-field augmentation vs original-packet training, no deployed authority."""
import json,sys,random,copy
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_continuation_v68 import SpanGateGenesis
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
    for arm in ('baseline','corrupted_prefix'):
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
            if arm=='corrupted_prefix':
                # Replace at most one preceding answer token per training example with model prediction.
                # Keep original next-token labels; diagnostic denoising objective, not a consistency guarantee.
                noisy=x.clone();changed=0
                with torch.no_grad():
                    predicted=logp.detach().argmax(-1)
                    for row in range(len(x)):
                        eligible=[i for i in range(1,x.shape[1]) if y[row,i-1]>=0 and y[row,i]>=0 and predicted[row,i-1]!=x[row,i]]
                        if eligible:
                            pos=eligible[0];noisy[row,pos]=predicted[row,pos-1];changed+=1
                if changed:
                    _,denoise=m(noisy,y);loss=.5*(base_loss+denoise)
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
        m.eval()
        @torch.no_grad()
        def decode(prompt,gold,k):
            prefix=tok.encode(prompt).ids;seq=list(gold[:k])
            for _ in range(min(24-len(seq),m.config.context-len(prefix)-len(seq))):
                lp,_=m(torch.tensor([prefix+seq]));seq.append(int(lp[0,-1].argmax()))
                txt=tok.decode(seq)
                if '<end>' in txt or '\\nHuman:' in txt or '\\nGenesis:' in txt:break
            return tok.decode(seq).split('<end>',1)[0].split('\\nHuman:',1)[0].split('\\nGenesis:',1)[0].strip()
        stats={k:dict(correct=0,total=0) for k in (0,)};first_errors=[]
        for r in test:
            for v in (8,10):
                p=project(r,'packet',v);target=short_answer(r);gold=tok.encode(' '+target+'\\n<end>').ids;prefix=tok.encode(p).ids
                with torch.no_grad():
                    lp,_=m(torch.tensor([(prefix+gold)[:-1]]));pred=lp[0,len(prefix)-1:].argmax(-1).tolist()
                first_errors.append(next((i for i,(a,b) in enumerate(zip(pred,gold)) if a!=b),len(gold)))
                for k,s in stats.items():
                    if k>=len(gold):continue
                    got=decode(p,gold,k);s['total']+=1;s['correct']+=got.casefold()==target.casefold()
        print(json.dumps(dict(protocol='integration-v70',arm=arm,stats=stats,first_error_hist={str(i):first_errors.count(i) for i in sorted(set(first_errors))},qualified=False,operational_accepted=0,caveat='Matched initial checkpoint, training examples and steps; extra forward pass in denoising arm; no gold prefix at evaluation, historical held roots, 24 token cap. Not independent reasoning or deployment.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
