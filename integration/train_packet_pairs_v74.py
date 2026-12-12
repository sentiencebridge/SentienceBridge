"""Matched packet-field augmentation vs original-packet training, no deployed authority."""
import json,sys,random,copy,re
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
    for arm in ('baseline','counterfactual_packet'):
        torch.manual_seed(9301);m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model'])
        rng=random.Random(9302);opt=torch.optim.AdamW(m.parameters(),lr=3e-5)
        for step in range(60):
            items=[]
            selected=rng.sample(train,8);replayed=rng.sample(replay,6)
            for ix,r in enumerate(selected[:8]):
                z=copy.deepcopy(r);k=rng.choice(labels);v=rng.randrange(8)
                if arm=='counterfactual_packet' and ix<4:z['context']['assessment']=k
                items.append((project(z,'packet',v),short_answer(z)))
            for r in replayed[:4]:items.append((project(r,'packet',rng.randrange(8)),short_answer(r)))
            x,y=batch(items,tok,m.config.context);m.train();logp,base_loss=m(x,y)
            loss=base_loss
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
        m.eval()
        # Fresh held question wording, same historical held roots; no answer prefix.
        def fresh(r):
            return re.sub(r'<query_start>.*?<query_end>','<query_start>What is your assessment of the evidence?<query_end>',project(r,'packet',0),count=1)
        @torch.no_grad()
        def decode(p):
            prefix=tok.encode(p).ids;seq=[]
            for _ in range(min(24,m.config.context-len(prefix))):
                lp,_=m(torch.tensor([prefix+seq]));seq.append(int(lp[0,-1].argmax()))
                text=tok.decode(seq,skip_special_tokens=False)
                if '<end>' in text or '\nHuman:' in text or '\nGenesis:' in text:break
            return tok.decode(seq,skip_special_tokens=False).split('<end>',1)[0].split('\nHuman:',1)[0].split('\nGenesis:',1)[0].strip()
        stats={}
        paired=0;pair_total=0;both=0
        for r in test:
            for k in labels:
                if k==r['context']['assessment']:continue
                z=copy.deepcopy(r);z['context']['assessment']=k
                a=short_answer(r);b=short_answer(z)
                if a==b:continue
                x=decode(project(r,'packet',10));y=decode(project(z,'packet',10));pair_total+=1;paired+=x!=y;both+=x.casefold()==a.casefold() and y.casefold()==b.casefold()
        for name,examples in [('historical',[(project(r,'packet',v),short_answer(r)) for r in test for v in (8,10)]),('fresh_wording',[(fresh(r),short_answer(r)) for r in test]),('other_intents',[(project(r,'packet',8),short_answer(r)) for r in list({(r['root'],r['intent']):r for r in other}.values())])]:
            correct=0;samples=[]
            for p,target in examples:
                got=decode(p);correct+=got.casefold()==target.casefold()
                if len(samples)<3:samples.append(dict(expected=target,actual=got))
            stats[name]=dict(correct=correct,total=len(examples),samples=samples)
        print(json.dumps(dict(protocol='integration-v74',arm=arm,stats=stats,paired=dict(total=pair_total,changed=paired,both_correct=both),qualified=False,operational_accepted=0,caveat='Fourth seed, paired assessment substitutions, historical held roots; no gold prefix, other intents measured, no deployment.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
