"""Genesis v16: matched state trace supervision versus direct answers."""
import collections, hashlib, itertools, json, random, re, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import Genesis, Config
from prepare_dialogue_v6 import build as build6
from prepare_dialogue_v7 import build as build7
from evaluate_dialogue_greedy import answer

def curriculum():
    train6,test6=build6()
    train7,test7=build7()
    train=list(train7)
    used={w.casefold() for r in train6+test6+train7+test7 for w in re.findall(r'[A-Za-z]+',r['prompt']+' '+r['expected'])}
    names=sorted({re.search(r'My name is (\w+)\.',r['prompt']).group(1) for r in train7 if r['category']=='name_paraphrase' and 'My name is ' in r['prompt']})
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou') if ''.join(x) not in used]
    rng=random.Random(881)
    rng.shuffle(pool)
    fresh=pool[:60]
    assert len(fresh)==60 and not set(fresh)&set(names)
    colors=['red','blue','green','yellow','white','black','orange','purple']
    def add(dst,q,a,c):
        dst.append(dict(prompt='Human: '+q+'\nGenesis:',expected=a,category=c))
    test=[]
    for group,dst in [(names,train),(fresh,test)]:
        for i,n in enumerate(group):
            other=group[(i+17)%len(group)]
            c,d=rng.sample(colors,2)
            if dst is train:
                prompts=[f'I go by {n}. What is my name?',f'You can call me {n}. What name did I give?',f'Please remember that I am {n}. Who am I?',f'My friends call me {n}. Tell me my name.']
            else:
                prompts=[f'People know me as {n}. Which name belongs to me?',f'The name I use is {n}. Can you repeat it?']
            for q in prompts:add(dst,q,f'Your name is {n}.','new_paraphrase')
            for a,b,x,y in [(n,other,c,d),(other,n,d,c)]:
                if dst is train:
                    prefix=f'{a} likes {x}. {b} likes {y}.'
                    questions=[f'What color does {a} like?',f'What color does {b} like?']
                else:
                    prefix=f'{a} prefers {x}. {b} prefers {y}.'
                    questions=[f'Which color is preferred by {a}?',f'Which color is preferred by {b}?']
                for q,expected in zip(questions,[x,y]):add(dst,prefix+' '+q,expected.capitalize()+'.','new_fact_binding')
            add(dst,f'My name is {n}.\nGenesis: Hello!\n<end>\nHuman: I have a book.\nGenesis: Okay.\n<end>\nHuman: What is my name?',f'Your name is {n}.','longer_recall')
    # Preserve the previous benchmark and prevent exact training prompt contamination.
    prior={r['prompt'] for r in train6+train7}
    regression=[r for r in test7 if r['prompt'] not in prior]
    reserved={r['prompt'] for r in test+regression}
    train=[r for r in train if r['prompt'] not in reserved]
    assert not reserved & {r['prompt'] for r in train}
    assert not {r['prompt'] for r in test}&prior
    rng.shuffle(train)
    return train,test,regression

from prepare_dialogue_v14 import curriculum as extended_curriculum
from prepare_transfer_v15 import build as transfer_probes
from prepare_reasoning_v16 import reasoning

def main(root,stories,out):
    root,stories,out=map(Path,(root,stories,out))
    out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('v13_targeted.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    # Expand position embeddings for both matched arms, retaining all learned positions.
    original_context=cfg.context
    cfg.context=256
    torch.manual_seed(1602)
    baseline=Genesis(cfg)
    state=ck['model'].copy()
    positions=baseline.positions.weight.detach().clone()
    positions[:original_context]=state['positions.weight']
    state['positions.weight']=positions
    baseline.load_state_dict(state)
    train,extra,conversation,test,regression,new_test,target_test,conversation_test=extended_curriculum()
    transfer_test=transfer_probes()
    direct,traced,state_test,trace_test=reasoning()
    print(json.dumps(dict(train=len(train),fresh=len(test),regression=len(regression))),flush=True)
    def encode(r):
        p=tok.encode(r['prompt']).ids
        f=tok.encode(r['prompt']+' '+r['expected']+'\n<end>').ids
        if f[:len(p)]!=p:
            # Match inference tokenization exactly; encode completion separately.
            f=p+tok.encode(' '+r['expected']+'\n<end>').ids
        assert len(f)<=cfg.context+1, (len(f),r)
        assert f[:len(p)]==p and len(f)>len(p)
        return f[:-1],[-100]*(len(p)-1)+f[len(p):]
    rows=[encode(r) for r in train]
    extra_rows=[encode(r) for r in extra]
    conversation_rows=[encode(r) for r in conversation]
    direct_rows=[encode(r) for r in direct]
    trace_rows=[encode(r) for r in traced]
    assert all(len(tok.encode(r['prompt']).ids)<cfg.context for r in test+regression+new_test+target_test+conversation_test+transfer_test+state_test+trace_test)
    story_ids={k:torch.tensor(tok.encode((stories/(k+'.txt')).read_text()).ids) for k in ('train','validation')}
    assert all(len(x)>cfg.context for x in story_ids.values())
    def story_batch(split,rng):
        ids=story_ids[split]
        starts=[rng.randrange(len(ids)-128) for _ in range(8)]
        return torch.stack([ids[i:i+128] for i in starts]),torch.stack([ids[i+1:i+129] for i in starts])
    @torch.no_grad()
    def story_loss(m):
        m.eval(); rng=random.Random(190)
        losses=[]
        for _ in range(20):
            x,y=story_batch('validation',rng)
            _,loss=m(x,y);losses.append(loss.item())
        return sum(losses)/len(losses)
    def step(m,opt,x,y):
        m.train()
        _,loss=m(x,y)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        return loss.item()
    def evaluate(m,tag):
        report={'story_validation_loss':story_loss(m)}
        for suite,probes in [('fresh',test),('regression',regression),('compositional',new_test),('targeted',target_test),('conversation',conversation_test),('transfer',transfer_test),('state',state_test),('trace',trace_test)]:
            results=[];counts=collections.defaultdict(lambda:[0,0])
            for r in probes:
                got=answer(m,tok,r['prompt'],max_tokens=80 if suite in ('conversation','trace') else 48)
                exact=got.casefold()==r['expected'].casefold()
                results.append(dict(r,actual=got,exact=exact))
                counts[r['category']][0]+=int(exact);counts[r['category']][1]+=1
            report[suite]=dict(correct=sum(r['exact'] for r in results),total=len(results),categories=dict(counts),results=results)
        (out/(tag+'_scores.json')).write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(version=tag,story_validation_loss=report['story_validation_loss'],**{k:{x:v for x,v in report[k].items() if x!='results'} for k in ('fresh','regression','compositional','targeted','conversation','transfer','state','trace')})),flush=True)
    evaluate(baseline,'v13_targeted')
    for tag,pretrain in [('v16_direct',False),('v16_traced',False)]:
        torch.manual_seed(42)
        m=Genesis(cfg)
        m.load_state_dict(state)
        active_rows=rows
        if pretrain:
            opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
            rng=random.Random(142)
            for i in range(1,1001):
                loss=step(m,opt,*story_batch('train',rng))
                if i==1 or i%200==0:print(json.dumps(dict(version=tag,phase='pretrain',step=i,loss=loss)),flush=True)
            print(json.dumps(dict(version=tag,phase='before_dialogue',story_validation_loss=story_loss(m))),flush=True)
        # Match dialogue sampling, steps, optimizer and dropout RNG across arms.
        torch.manual_seed(143)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
        rng=random.Random(42)
        replay_rng=random.Random(991)
        for i in range(1,1501):
            pairs=rng.choices(active_rows,k=2)+rng.choices(extra_rows,k=2)+rng.choices(conversation_rows,k=2)+rng.choices(direct_rows if tag=='v16_direct' else trace_rows,k=2)
            length=max(len(x) for x,y in pairs)
            x=torch.tensor([x+[0]*(length-len(x)) for x,y in pairs])
            y=torch.tensor([y+[-100]*(length-len(y)) for x,y in pairs])
            m.train()
            _,dialogue_loss=m(x,y)
            sx,sy=story_batch('train',replay_rng)
            _,language_loss=m(sx,sy)
            joint=dialogue_loss+0.25*language_loss
            assert torch.isfinite(joint)
            opt.zero_grad(set_to_none=True);joint.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            loss=joint.item()
            if i==1 or i%200==0:print(json.dumps(dict(version=tag,phase='mixed',step=i,loss=loss,dialogue_loss=dialogue_loss.item(),language_loss=language_loss.item())),flush=True)
        torch.save(dict(model=m.state_dict(),config=vars(cfg),steps=1500,pretrain_steps=1000 if pretrain else 0),out/(tag+'.pt'))
        evaluate(m,tag)
    tok.save(str(out/'tokenizer.json'))
    (out/'curriculum_manifest.json').write_text(json.dumps(dict(train=len(train),fresh=len(test),regression=len(regression),compositional=len(new_test),targeted=len(target_test),extra=len(extra),conversation_train=len(conversation),conversation_test=len(conversation_test),transfer_test=len(transfer_test),state_test=len(state_test),trace_test=len(trace_test),direct_train=len(direct),traced_train=len(traced),train_sha256=hashlib.sha256(json.dumps(train+extra+conversation+direct+traced,sort_keys=True).encode()).hexdigest()),indent=2))

if __name__=='__main__':
    main(*sys.argv[1:])
