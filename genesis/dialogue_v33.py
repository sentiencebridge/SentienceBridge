"""Synthetic dialogue curriculum: supplied history, held-out wording and values."""
import random,json
import torch
from evaluate_dialogue_greedy import answer

def dialogue(rng,names,split):
    a,b=rng.sample(names,2)
    vals={'train':['painting','reading','swimming','gardening','drawing','walking'],
          'val':['cooking','singing','dancing'],'test':['cycling','writing','hiking']}[split]
    activity=rng.choice(vals)
    kind=rng.randrange(6)
    variant=rng.randrange(2) if split=='train' else (2 if split=='val' else 3)
    if kind==0:
        history=f'My name is {a}.'
        reply='Nice to meet you.'
        q=['What is my name?','Can you tell me my name?','Which name did I introduce myself with?','What should you call me?'][variant]
        expected=f'Your name is {a}.';key=a
    elif kind==1:
        history=f'I enjoy {activity}.'
        reply='Thanks for telling me.'
        q=['What do I enjoy?','What activity do I like?','What did I say I enjoy doing?','Which activity is my favorite?'][variant]
        expected=f'You enjoy {activity}.';key=activity
    elif kind==2:
        history=f'My friend is named {a}. Actually, their name is {b}.'
        reply='Thanks for the correction.'
        q=['What is my friend called?','What is my friend\'s name?','Which name is correct for my friend?','Who did I say my friend was?'][variant]
        expected=f'Your friend is named {b}.';key=b
    elif kind==3:
        history=f'I live in {a}. My friend lives in {b}.'
        reply='I see.'
        q=['Where do I live?','Tell me where I live.','What place did I say I live in?','Which place is my home?'][variant]
        expected=f'You live in {a}.';key=a
    elif kind==4:
        history=f'My friend is named {a}.'
        reply='Thanks for sharing.'
        q=['What is my favorite food?','Do you know what I like to eat?','Did I tell you my favorite meal?','Can you tell which food I prefer?'][variant]
        expected='I do not know your favorite food.';key='do not know'
    else:
        history=f'My name is {a}.'
        reply='Hello.'
        q=['What is your name?','Who are you?','What should I call you?','What are you called?'][variant]
        expected='My name is Genesis.';key='Genesis'
    return dict(prompt='Human: '+history+'\nGenesis: '+reply+'\nHuman: '+q+'\nGenesis:',expected=expected,key=key,category='dialogue_'+str(kind))

def dialogue_set(names,split,seed,n):
    rng=random.Random(seed)
    return [dialogue(rng,names,split) for _ in range(n)]

@torch.no_grad()
def evaluate_language(m,tok,format_prompt,rows,story_ids,tag,step,out,phase):
    m.eval()
    results=[]
    for r in rows:
        got=answer(m,tok,format_prompt(r['prompt']),max_tokens=32)
        results.append(dict(r,actual=got,exact=got.casefold()==r['expected'].casefold(),contains_key=r['key'].casefold() in got.casefold()))
    rng=random.Random(3388);losses=[]
    for _ in range(12):
        starts=[rng.randrange(len(story_ids)-96) for _ in range(4)]
        x=torch.stack([story_ids[i:i+96] for i in starts])
        y=torch.stack([story_ids[i+1:i+97] for i in starts])
        _,loss=m(x,y);losses.append(float(loss))
    report=dict(model=tag,step=step,phase=phase,dialogue_exact=sum(r['exact'] for r in results),dialogue_key=sum(r['contains_key'] for r in results),dialogue_total=len(results),story_loss=sum(losses)/len(losses),samples=results[:8])
    if phase=='test':
        report['open_samples']=[dict(prompt=p,actual=answer(m,tok,format_prompt(p),max_tokens=48)) for p in ['Human: Hello, how are you?\nGenesis:','Human: What can you tell me about yourself?\nGenesis:','Human: I had a difficult day.\nGenesis:','Human: Why do people ask questions?\nGenesis:']]
    (out/f'{tag}_language_{phase}_{step}.json').write_text(json.dumps(dict(report,results=results),indent=2))
    print(json.dumps(report),flush=True)
    return report
