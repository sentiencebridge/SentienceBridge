"""V34 balanced conversational pairs and diverse response curriculum.
No answer extraction during inference; only prompt strings reach the model.
"""
import random
from dialogue_v33 import dialogue as original_dialogue

def paired_dialogue(rng,names,split):
    a,b=rng.sample(names,2)
    activities={'train':['painting','reading','swimming','gardening','drawing','walking','running','fishing'],
                'val':['cooking','singing','dancing'],'test':['cycling','writing','hiking']}[split]
    act=rng.choice(activities)
    k=rng.randrange(3)
    v=rng.randrange(4) if split=='train' else (4 if split=='val' else 5)
    if k==0:
        history=[f'My name is {a}.',f'You can call me {a}.',f'I am {a}.',f'I go by {a}.',f'Let me introduce myself. I am {a}.',f'People call me {a}.'][v]
        q1=['What is my name?','What should you call me?','Who am I?','Can you recall my name?','Which name did I give you?','How should you address me?'][v]
        q2=['What is your name?','What should I call you?','Who are you?','Can you tell me your name?','Which name do you use?','How should I address you?'][v]
        answers=[(q1,f'Your name is {a}.',a,'human_identity'),(q2,'My name is Genesis.','Genesis','assistant_identity')]
    elif k==1:
        history=[f'I live in {a}. My friend lives in {b}.',f'My home is in {a}. My friend lives in {b}.',f'I am from {a}. My friend is from {b}.',f'{b} is where my friend lives. I live in {a}.',f'My friend resides in {b}. My home is {a}.',f'I reside in {a}, while my friend resides in {b}.'][v]
        q1=['Where do I live?','What is my home?','Where am I from?','Which place do I live in?','What is my place of residence?','Which town is mine?'][v]
        q2=['Where does my friend live?','What is my friend\'s home?','Where is my friend from?','Which place does my friend live in?','What is my friend\'s place of residence?','Which town is my friend\'s?'][v]
        answers=[(q1,f'You live in {a}.',a,'human_home'),(q2,f'Your friend lives in {b}.',b,'friend_home')]
    else:
        history=[f'I enjoy {act}.',f'I like {act}.',f'My hobby is {act}.',f'I love {act}.',f'In my free time I enjoy {act}.',f'I spend my spare time {act}.'][v]
        q1=['What do I enjoy?','What is my hobby?','What do I like doing?','What activity do I love?','How do I spend my free time?','What is my preferred pastime?'][v]
        q2=['What is my favorite food?','What do I like to eat?','Do you know my favorite meal?','What food do I prefer?','Did I mention a favorite dish?','Which meal is my favorite?'][v]
        answers=[(q1,f'You enjoy {act}.',act,'preference'),(q2,'I do not know your favorite food.','do not know','unknown')]
    prefix='Human: '+history+'\nGenesis: Thanks for sharing.\nHuman: '
    return [dict(prompt=prefix+q+'\nGenesis:',expected=ans,key=key,category=cat) for q,ans,key,cat in answers]

def social(rng,split):
    v=rng.randrange(3) if split=='train' else (3 if split=='val' else 4)
    rows=[
      (['Hello.','Hi there.','Good morning.','Greetings.','Hey there.'],'Hello! How can I help?','Hello','greeting'),
      (['Thank you.','Thanks for helping.','I appreciate your help.','Many thanks.','I am grateful for your help.'],"You are welcome.",'welcome','thanks'),
      (['I feel sad.','I am having a hard time.','Today has been rough.','Things have been difficult.','I have had a rough day.'],'I am sorry to hear that. Would you like to talk about it?','sorry','support'),
      (['Are you human?','Are you a person?','Are you a human being?','Are you an actual human?','Are you a real person?'],'No. I am an experimental language model.','language model','identity'),
      (['What can you do?','How can you help?','What are your abilities?','What kinds of things can you do?','What can I ask you to do?'],'I can try to answer questions using the information you give me.','answer questions','capability'),
      (['Do you know everything?','Can you answer every question?','Do you have all the answers?','Is there anything you do not know?','Are all your answers correct?'],'No. I can make mistakes and I do not know everything.','mistakes','limits')
    ]
    prompts,ans,key,cat=rng.choice(rows)
    return dict(prompt='Human: '+prompts[v]+'\nGenesis:',expected=ans,key=key,category='social_'+cat)

def batch_dialogue(rng,names):
    return paired_dialogue(rng,names,'train')+[social(rng,'train')]

def evaluation_set(names,split,seed,n):
    rng=random.Random(seed)
    rows=[]
    for i in range(n//3):
        pair=paired_dialogue(rng,names,split)
        rows.extend([dict(r,pair=i) for r in pair])
        rows.append(social(rng,split))
    return rows

import torch,json
from evaluate_dialogue_greedy import answer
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
    from collections import defaultdict
    groups=defaultdict(list);pairs=defaultdict(list)
    for r in results:
        groups[r['category']].append(r['exact'])
        if 'pair' in r:pairs[r['pair']].append(r['exact'])
    report=dict(categories={k:[sum(v),len(v)] for k,v in groups.items()},paired_correct=sum(all(v) for v in pairs.values()),paired_total=len(pairs),model=tag,step=step,phase=phase,dialogue_exact=sum(r['exact'] for r in results),dialogue_key=sum(r['contains_key'] for r in results),dialogue_total=len(results),story_loss=sum(losses)/len(losses),samples=results[:8])
    if phase=='test':
        report['open_samples']=[dict(prompt=p,actual=answer(m,tok,format_prompt(p),max_tokens=48)) for p in ['Human: Hello, how are you?\nGenesis:','Human: What can you tell me about yourself?\nGenesis:','Human: I had a difficult day.\nGenesis:','Human: Why do people ask questions?\nGenesis:','Human: Can we talk about something interesting?\nGenesis:']]
    (out/f'{tag}_language_{phase}_{step}.json').write_text(json.dumps(dict(report,results=results),indent=2))
    print(json.dumps(report),flush=True)
    return report
