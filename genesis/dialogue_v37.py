"""V37: matched auxiliary grounding supervision for conversational facts.
Both arms receive identical dialogue rows. Only the grounded arm receives
training-only span supervision. The model remains unchanged at inference.
"""
import random,json,collections
import torch
from evaluate_dialogue_greedy import answer
from dialogue_v35 import clean_history

def scene(rng,names,split,kind=None):
    a,b=rng.sample(names,2)
    k=rng.randrange(5) if kind is None else kind
    acts={'train':['reading','painting','swimming','gardening','walking','fishing','drawing','skating','baking','sewing','camping','running','dancing','knitting','jogging','photography'],
          'val':['singing','cooking'],'test':['rowing','surfing','climbing']}
    foods={'train':['rice','bread','apples','beans','soup','cheese','eggs','salad','fish','pasta','potatoes','peaches'],
           'val':['pears','tomatoes'],'test':['mushrooms','oranges','pancakes']}
    act=rng.choice(acts[split]);food=rng.choice(foods[split])
    def pick(*forms):
        assert len(forms)==6
        return forms[rng.randrange(4) if split=='train' else 4 if split=='val' else 5]
    name=pick(f'My name is {a}.',f'I go by {a}.',f'You may call me {a}.',f'I introduce myself as {a}.',f'I use the name {a}.',f'The name people use for me is {a}.')
    hobby=pick(f'I enjoy {act}.',f'My hobby is {act}.',f'I like spending time {act}.',f'My favorite activity is {act}.',f'I spend my leisure hours {act}.',f'For recreation I usually choose {act}.')
    meal=pick(f'My favorite food is {food}.',f'I prefer eating {food}.',f'The food I love is {food}.',f'I like {food} best.',f'My preferred dish is {food}.',f'Of all meals I most enjoy {food}.')
    qname=pick('What is my name?','Who am I?','What do you call me?','Which name did I give you?','What name do I go by?','What is the name I use for myself?')
    qself=pick('What is your name?','Who are you?','What should I call you?','Which name belongs to you?','What name do you go by?','What is the name you use for yourself?')
    qact=pick('What is my hobby?','What activity do I like?','Which pastime do I prefer?','What do I do for fun?','How do I spend my leisure hours?','Which recreational activity did I mention?')
    qfood=pick('What is my favorite food?','What do I like eating?','Which food do I prefer?','What meal do I like best?','Which dish is my favorite?','Which meal did I say I most enjoy?')
    # Each tuple contains the natural question, target response, fact sentence,
    # and value span. Null spans denote responses not copied from user evidence.
    def qa(q,response,fact=None,value=None):return (q,response,fact,value)
    if k==0:
        facts=[name,hobby];qs=[qa(qname,f'Your name is {a}.',name,a),qa(qact,f'You enjoy {act}.',hobby,act)]
    elif k==1:
        own=pick(f'I live in {a}.',f'My home is {a}.',f'I reside in {a}.',f'I am from {a}.',f'My residence is {a}.',f'The place I call home is {a}.')
        friend=pick(f'My friend lives in {b}.',f'My friend is from {b}.',f'My friend resides in {b}.',f'My friend calls {b} home.',f'My friend has a home in {b}.',f'The place my friend calls home is {b}.')
        facts=[own,friend]
        qs=[qa(pick('Where do I live?','What is my home?','Where am I from?','What is my hometown?','Where is my residence?','Which place did I say was my own home?'),f'You live in {a}.',own,a),
            qa(pick('Where does my friend live?','Where is my friend from?',"What is my friend's home?",'Where does my friend reside?',"Where is my friend's residence?",'Which place did I say was my friend’s home?'),f'Your friend lives in {b}.',friend,b)]
    elif k==2:
        facts=[hobby,meal];qs=[qa(qact,f'You enjoy {act}.',hobby,act),qa(qfood,f'Your favorite food is {food}.',meal,food)]
    elif k==3:
        friend=pick(f'My friend is named {a}.',f'My friend is called {a}.',f'My friend goes by {a}.',f'I have a friend named {a}.',f'My friend uses the name {a}.',f'The name of someone I call a friend is {a}.')
        change=pick(f'Correction: my friend is named {b}.',f'Actually my friend is called {b}.',f'My friend really goes by {b}.',f'I was wrong. My friend is named {b}.',f'Let me revise that: my friend is {b}.',f'The previous name was wrong; my friend uses {b}.')
        q=pick('Who is my friend?',"What is my friend's name?",'What do I call my friend?','Can you recall my friend’s name?','Which name is my friend’s?','What name did I say my friend uses?')
        facts=[friend];qs=[qa(q,f'Your friend is named {a}.',friend,a),qa(change+' '+q,f'Your friend is named {b}.',change,b)]
    else:
        known=rng.random()<.5
        facts=[name,meal if known else hobby]
        # Independently contrast speaker identity with user identity; vary whether
        # a preference is known. The same question can have different answers.
        qs=[qa(qself,'My name is Genesis.'),qa(qfood,f'Your favorite food is {food}.',meal,food) if known else qa(qfood,'I do not know your favorite food.')]
        if rng.random()<.5:qs[0]=qa(qname,f'Your name is {a}.',name,a)
    rng.shuffle(facts)
    if k!=3 and rng.random()<.5:qs.reverse()
    return dict(kind=k,turns=[qa(' '.join(facts),'Thanks for sharing.'),*qs])

def episodes(names,split,seed,n):
    rng=random.Random(seed)
    return [scene(rng,names,split,i%5) for i in range(n)]

@torch.no_grad()
def rows_for_scene(ep,model=None,tok=None,formatter=None,max_tokens=20):
    history='';rows=[]
    for i,(question,expected,fact,value) in enumerate(ep['turns']):
        prompt=history+'Human: '+question+'\nGenesis:'
        row=dict(prompt=prompt,expected=expected,category='grounded_dialogue_'+str(ep['kind']))
        if fact is not None:
            # Locate the fact within a human turn, never an assistant echo.
            start=-1
            offset=0
            for line in prompt.splitlines(keepends=True):
                if line.startswith('Human: ') and fact in line:start=offset+line.index(fact)
                offset+=len(line)
            assert start>=0 and value in fact
            row.update(ground_fact=fact,ground_start=start,ground_value=value)
        rows.append(row)
        if i<2:
            response=expected if model is None else answer(model,tok,formatter(prompt),max_tokens=max_tokens)
            history=prompt+' '+clean_history(response)+'\n'
    return rows

def span_indices(row,tok,formatter):
    p=formatter(row['prompt']);enc=tok.encode(p)
    # The formatter adds query markers only in the last human turn. Map
    # the original offset rather than matching assistant-generated echoes.
    original=row['prompt'];start=row['ground_start'];fact=row['ground_fact']
    marker=p.rfind('<query_start>')
    assert marker>=0
    # At the boundary, a fact starts after the inserted opening marker.
    if start>=marker:start+=len('<query_start>')
    assert p[start:start+len(fact)]==fact,(p,start,fact)
    end=start+len(fact);vstart=start+fact.rfind(row['ground_value']);vend=vstart+len(row['ground_value'])
    evidence=[j for j,(a,b) in enumerate(enc.offsets) if a<end and b>start]
    value=[j for j,(a,b) in enumerate(enc.offsets) if a<vend and b>vstart]
    assert evidence and value and set(value)<=set(evidence) and max(evidence)<len(enc.ids)-1
    return enc,len(enc.ids)-1,evidence,value

@torch.no_grad()
def evaluate_grounding(m,tok,formatter,eps,tag,step,out,phase):
    m.eval();records=[]
    for idx,ep in enumerate(eps):
        rows=rows_for_scene(ep,m,tok,formatter,max_tokens=20)
        for turn,r in enumerate(rows,1):
            prompt=formatter(r['prompt'])
            assert len(tok.encode(prompt).ids)+24<=m.config.context
            actual=answer(m,tok,prompt,max_tokens=20)
            d=dict(episode=idx,kind=ep['kind'],turn=turn,prompt=r['prompt'],expected=r['expected'],actual=actual,exact=actual.casefold()==r['expected'].casefold())
            if 'ground_fact' in r:
                enc,pos,evidence,value=span_indices(r,tok,formatter);m(torch.tensor([enc.ids]))
                d.update(evidence_mass=float(m.evidence_attention[0,pos,evidence].exp().sum()),
                         role_value_mass=float(m.role_attention[0,pos,value].exp().sum()),
                         pointer_value_mass=float(m.pointer_attention[0,pos,value].sum()),
                         value_present=r['ground_value'].casefold() in actual.casefold())
            records.append(d)
    groups=collections.defaultdict(list)
    for r in records:groups[r['episode']].append(r['exact'])
    follow=[r for r in records if r['turn']>1];ground=[r for r in records if 'value_present' in r]
    result=dict(correct=sum(r['exact'] for r in records),total=len(records),followup_correct=sum(r['exact'] for r in follow),followup_total=len(follow),
        full_episodes=sum(all(x) for x in groups.values()),episodes=len(groups),
        value_correct=sum(r['value_present'] for r in ground),value_total=len(ground),
        by_kind={str(k):[sum(r['exact'] for r in follow if r['kind']==k),sum(r['kind']==k for r in follow)] for k in range(5)},
        masses={k:sum(r[k] for r in ground)/max(1,len(ground)) for k in ('evidence_mass','role_value_mass','pointer_value_mass')})
    report=dict(model=tag,step=step,phase=phase,grounding=result)
    if phase=='test':report['samples']=[r for r in records if r['episode']<5]
    (out/f'{tag}_grounding_{phase}_{step}.json').write_text(json.dumps(dict(report,records=records),indent=2))
    print(json.dumps(report),flush=True)
    return result
