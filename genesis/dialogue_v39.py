"""V39: diverse multi-token values and contrastive intent scenes.
Train/validation/test value pools and surface forms are explicitly separated.
No extraction or forced copying during inference.
"""
import random,json,collections
import torch
from dialogue_v37 import rows_for_scene
from dialogue_v38 import evaluate_copy
from evaluate_dialogue_greedy import answer

ACTS={
 'train':['reading novels','painting landscapes','swimming laps','gardening indoors','walking dogs','fishing at dawn','drawing portraits','skating outside','baking cakes','sewing clothes','camping outdoors','running trails','dancing salsa','knitting scarves','jogging slowly','taking photographs'],
 'val':['playing chess','making pottery','collecting stamps'],
 'test':['building kites','watching birds','repairing clocks','making candles','folding paper','playing violin']}
FOODS={
 'train':['brown rice','fresh bread','green apples','black beans','tomato soup','soft cheese','fried eggs','fruit salad','grilled fish','fresh pasta','baked potatoes','sweet peaches','roasted carrots','white rice','spicy noodles','plain yogurt'],
 'val':['roasted peppers','red grapes','sweet corn'],
 'test':['lemon chicken','steamed dumplings','blueberry muffins','roasted squash','garlic mushrooms','chocolate pudding']}
def scene(rng,names,split,kind=None):
    k=rng.randrange(5) if kind is None else kind
    a,b,c,d=rng.sample(names,4)
    act=rng.choice(ACTS[split]);food=rng.choice(FOODS[split])
    # Extra values have multiple words, including multi-token arbitrary names.
    own=a+' '+c;friend=b+' '+d
    def pick(*forms):
        assert len(forms)==4
        return forms[rng.randrange(2) if split=='train' else 2 if split=='val' else 3]
    name=pick(f'My name is {own}.',f'Call me {own}.',f'I introduce myself as {own}.',f'The name on my personal card is {own}.')
    hobby=pick(f'I enjoy {act}.',f'My favorite activity is {act}.',f'My pastime is {act}.',f'The activity I choose in my free time is {act}.')
    meal=pick(f'My favorite food is {food}.',f'I prefer eating {food}.',f'My preferred meal is {food}.',f'The dish I would choose first is {food}.')
    home=pick(f'I live in {own}.',f'My home is {own}.',f'I reside in {own}.',f'The town I personally call home is {own}.')
    other=pick(f'My friend lives in {friend}.',f'My friend is from {friend}.',f'My friend resides in {friend}.',f'The town that my friend calls home is {friend}.')
    qn=pick('What is my name?','Who am I?','What name do I use?','What name is on my personal card?')
    qa=pick('What is my hobby?','What activity do I like?','What is my pastime?','What activity do I choose in my free time?')
    qf=pick('What is my favorite food?','What do I like eating?','What meal do I prefer?','Which dish would I choose first?')
    qh=pick('Where do I live?','What is my home?','Where do I reside?','Which town do I personally call home?')
    qo=pick('Where does my friend live?','Where is my friend from?','Where does my friend reside?','Which town does my friend call home?')
    qs=pick('What is your name?','Who are you?','What name do you use?','What name belongs to you, not me?')
    def row(q,r,f=None,v=None):return (q,r,f,v)
    if k==0:facts=[name,hobby];questions=[row(qn,f'Your name is {own}.',name,own),row(qa,f'You enjoy {act}.',hobby,act)]
    elif k==1:facts=[home,other];questions=[row(qh,f'You live in {own}.',home,own),row(qo,f'Your friend lives in {friend}.',other,friend)]
    elif k==2:facts=[hobby,meal];questions=[row(qa,f'You enjoy {act}.',hobby,act),row(qf,f'Your favorite food is {food}.',meal,food)]
    elif k==3:
        fact=pick(f'My friend is named {own}.',f'My friend is called {own}.',f'My friend goes by {own}.',f'The name my friend uses is {own}.')
        change=pick(f'Correction: my friend is named {friend}.',f'Actually my friend is called {friend}.',f'My friend really goes by {friend}.',f'I need to correct the earlier name: my friend uses {friend}.')
        q=pick('Who is my friend?',"What is my friend's name?",'What does my friend go by?','Which name belongs to my friend?')
        facts=[fact];questions=[row(q,f'Your friend is named {own}.',fact,own),row(change+' '+q,f'Your friend is named {friend}.',change,friend)]
    else:
        known=rng.random()<.5
        facts=[name,meal if known else hobby];questions=[row(qs,'My name is Genesis.'),row(qf,f'Your favorite food is {food}.',meal,food) if known else row(qf,'I do not know your favorite food.')]
    rng.shuffle(facts)
    if k!=3 and rng.random()<.5:questions.reverse()
    return dict(kind=k,turns=[row(' '.join(facts),'Thanks for sharing.'),*questions])
def episodes(names,split,seed,n):
    rng=random.Random(seed)
    return [scene(rng,names,split,i%5) for i in range(n)]
@torch.no_grad()
def evaluate_complete(m,tok,formatter,eps,tag,step,out,phase):
    m.eval();records=[]
    for i,ep in enumerate(eps):
        for j,r in enumerate(rows_for_scene(ep,m,tok,formatter,max_tokens=24)):
            p=formatter(r['prompt']);assert len(tok.encode(p).ids)+24<=m.config.context
            got=answer(m,tok,p,max_tokens=24)
            val=r.get('ground_value');words=val.split() if val else []
            records.append(dict(episode=i,kind=ep['kind'],turn=j+1,expected=r['expected'],actual=got,prompt=r['prompt'],
              exact=got.casefold()==r['expected'].casefold(),value=val,
              complete=bool(val and val.casefold() in got.casefold()),
              partial=bool(val and words[0].casefold() in got.casefold() and val.casefold() not in got.casefold())))
    follow=[r for r in records if r['turn']>1];values=[r for r in follow if r['value']]
    result=dict(correct=sum(r['exact'] for r in records),total=len(records),followup_correct=sum(r['exact'] for r in follow),followup_total=len(follow),
      complete=sum(r['complete'] for r in values),partial=sum(r['partial'] for r in values),value_total=len(values),
      by_kind={str(k):[sum(r['exact'] for r in follow if r['kind']==k),sum(r['kind']==k for r in follow)] for k in range(5)})
    report=dict(model=tag,step=step,phase=phase,complete_values=result)
    if phase=='test':report['samples']=follow[:10]
    (out/f'{tag}_complete_{phase}_{step}.json').write_text(json.dumps(dict(report,records=records),indent=2))
    print(json.dumps(report),flush=True);return result
