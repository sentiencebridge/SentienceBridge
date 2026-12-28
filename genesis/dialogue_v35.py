"""V35 three-turn dialogue episodes and generated-history evaluation.

User turns are fixed by a synthetic scenario; assistant turns are generated
autoregressively in rollout mode. No gold assistant response is inserted in
the rollout history. Training/validation/test question and statement forms
are partitioned, with distinct synthetic names and preference values.
"""
import random,json,collections
import torch
from evaluate_dialogue_greedy import answer

def choose(rng,split,forms):
    # Four train forms, one validation form, one test form.
    assert len(forms)==6
    return forms[rng.randrange(4) if split=='train' else 4 if split=='val' else 5]

def episode(rng,names,split,kind=None):
    a,b=rng.sample(names,2)
    activity=rng.choice({'train':['painting','reading','swimming','gardening','drawing','walking','running','fishing','baking','sewing','skating','knitting'],
                         'val':['cooking','singing','dancing'],
                         'test':['cycling','writing','hiking']}[split])
    food=rng.choice({'train':['rice','apples','bread','soup','pasta','fish','eggs','salad'],
                     'val':['pears','cheese','beans'],
                     'test':['carrots','pizza','noodles']}[split])
    k=rng.randrange(5) if kind is None else kind
    pick=lambda *forms:choose(rng,split,forms)
    if k==0:
        initial=pick(f'My name is {a} and I like {activity}.',f'I am {a} and I enjoy {activity}.',f'Call me {a}, and my hobby is {activity}.',f'I go by {a} and I love {activity}.',f'Let me introduce myself as {a}; I enjoy {activity}.',f'People know me as {a}, and in my free time I like {activity}.')
        qa=(pick('What is my name?','What should you call me?','Who am I?','Can you recall my name?','Which name did I give you?','How should you address me?'),f'Your name is {a}.')
        qb=(pick('What do I enjoy?','What is my hobby?','What do I like doing?','What activity do I love?','How do I spend my free time?','What is my preferred pastime?'),f'You enjoy {activity}.')
    elif k==1:
        initial=pick(f'I live in {a} and my friend lives in {b}.',f'My home is in {a}, and my friend is from {b}.',f'I am from {a} and my friend is from {b}.',f'{b} is where my friend lives, while I live in {a}.',f'My friend resides in {b}, but my home is {a}.',f'I reside in {a}, whereas my friend resides in {b}.')
        qa=(pick('Where do I live?','What is my home?','Where am I from?','Which place do I live in?','What is my place of residence?','Which town is mine?'),f'You live in {a}.')
        qb=(pick('Where does my friend live?',"What is my friend's home?",'Where is my friend from?','Which place does my friend live in?', "What is my friend's place of residence?", "Which town is my friend's?"),f'Your friend lives in {b}.')
    elif k==2:
        initial=pick(f'I like {activity} and my favorite food is {food}.',f'I enjoy {activity} and I love eating {food}.',f'My hobby is {activity} and my favorite meal is {food}.',f'I love {activity}, and I like to eat {food}.',f'In my free time I enjoy {activity}, and I prefer eating {food}.',f'I spend my spare time {activity}, and my preferred dish is {food}.')
        qa=(pick('What do I enjoy?','What is my hobby?','What do I like doing?','What activity do I love?','How do I spend my free time?','What is my preferred pastime?'),f'You enjoy {activity}.')
        qb=(pick('What is my favorite food?','What do I like to eat?','What is my favorite meal?','What food do I prefer?','What dish did I mention?','Which meal is my favorite?'),f'Your favorite food is {food}.')
    elif k==3:
        initial=pick(f'My friend is named {a}.',f'My friend is called {a}.',f'I have a friend named {a}.',f'My friend goes by {a}.',f'I know a friend called {a}.',f'One of my friends is known as {a}.')
        qa=(pick("What is my friend's name?",'What is my friend called?','Who is my friend?','Can you name my friend?','Which name belongs to my friend?','Who did I say my friend was?'),f'Your friend is named {a}.')
        qb=(pick(f'Actually, their name is {b}. What is the correct name?',f'I was mistaken; my friend is {b}. Who is my friend?',f'Correction: my friend is called {b}. What is their name?',f'My friend is really named {b}. Can you recall the name?',f'That was wrong; my friend is named {b}. Which name is correct?',f'Let me correct that: my friend goes by {b}. Who is my friend now?'),f'Your friend is named {b}.')
    else:
        initial=pick(f'My name is {a}.',f'You can call me {a}.',f'I am {a}.',f'I go by {a}.',f'Let me introduce myself as {a}.',f'People call me {a}.')
        qa=(pick('What is your name?','Who are you?','What should I call you?','Can you tell me your name?','Which name do you use?','How should I address you?'),'My name is Genesis.')
        qb=(pick('What is my favorite food?','What do I like to eat?','Do you know my favorite meal?','What food do I prefer?','Did I mention a favorite dish?','Which meal is my favorite?'),'I do not know your favorite food.')
    # Recombine question order except for the explicitly chronological correction.
    if k!=3 and rng.random()<.5:qa,qb=qb,qa
    return dict(kind=k,turns=[(initial,'Thanks for sharing.'),qa,qb])

def episodes(names,split,seed,n):
    rng=random.Random(seed)
    return [episode(rng,names,split,i%5) for i in range(n)]

def clean_history(response):
    # Remove only protocol delimiters, never replace incorrect answers with gold.
    for marker in ('<query_start>','<query_end>','<end>','\nHuman:','\nGenesis:'):
        response=response.replace(marker,' ')
    return response.replace('\n',' ').strip()

@torch.no_grad()
def episode_rows(ep,model=None,tok=None,formatter=None,max_tokens=20):
    history='';rows=[]
    for i,(question,expected) in enumerate(ep['turns']):
        prompt=history+'Human: '+question+'\nGenesis:'
        rows.append(dict(prompt=prompt,expected=expected,key=expected,category='episode_'+str(ep['kind'])))
        if i<2:
            response=expected if model is None else answer(model,tok,formatter(prompt),max_tokens=max_tokens)
            history=prompt+' '+clean_history(response)+'\n'
    return rows

@torch.no_grad()
def evaluate_rollouts(model,tok,formatter,eps,tag,step,out,phase):
    model.eval()
    records=[]
    for mode in ('gold_history','generated_history'):
        for idx,ep in enumerate(eps):
            history=''
            for i,(question,expected) in enumerate(ep['turns']):
                prompt=history+'Human: '+question+'\nGenesis:'
                formatted=formatter(prompt)
                assert len(tok.encode(formatted).ids)+32<=model.config.context,'Rollout context exceeds configured window'
                actual=answer(model,tok,formatted,max_tokens=32)
                records.append(dict(mode=mode,episode=idx,kind=ep['kind'],turn=i+1,prompt=prompt,expected=expected,actual=actual,exact=actual.casefold()==expected.casefold()))
                history=prompt+' '+clean_history(actual if mode=='generated_history' else expected)+'\n'
    summary={}
    for mode in ('gold_history','generated_history'):
        rows=[r for r in records if r['mode']==mode]
        groups=collections.defaultdict(list)
        for r in rows:groups[r['episode']].append(r['exact'])
        summary[mode]=dict(correct=sum(r['exact'] for r in rows),total=len(rows),full_episodes=sum(all(v) for v in groups.values()),episodes=len(groups),
            followup_correct=sum(r['exact'] for r in rows if r['turn']>1),followup_total=sum(r['turn']>1 for r in rows),
            by_kind={str(k):[sum(r['exact'] for r in rows if r['kind']==k and r['turn']>1),sum(r['kind']==k and r['turn']>1 for r in rows)] for k in range(5)})
    report=dict(model=tag,step=step,phase=phase,rollouts=summary)
    if phase=='test':
        report['samples']=[r for r in records if r['mode']=='generated_history' and r['episode']<5]
    (out/f'{tag}_rollouts_{phase}_{step}.json').write_text(json.dumps(dict(report,records=records),indent=2))
    print(json.dumps(report),flush=True)
    return summary
