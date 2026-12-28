"""V36 compositional dialogue curriculum: separately sampled statement and question
forms, known/unknown preference contrasts, reversed fact order and unseen values.
The original V35 evaluation remains untouched. All inference remains neural.
"""
import random
from dialogue_v35 import episode_rows,evaluate_rollouts

def episode(rng,names,split,kind=None):
    a,b=rng.sample(names,2)
    k=rng.randrange(5) if kind is None else kind
    act=rng.choice({'train':['painting','reading','swimming','gardening','drawing','walking','running','fishing','baking','sewing','skating','knitting','chess','football','photography','camping','jogging','dancing'],
                    'val':['cooking','singing'],'test':['cycling','writing','hiking']}[split])
    food=rng.choice({'train':['rice','apples','bread','soup','pasta','fish','eggs','salad','potatoes','cheese','peaches','beans'],
                     'val':['pears','tomatoes'],'test':['carrots','pizza','noodles']}[split])
    def pick(train,val,test):
        return rng.choice({'train':train,'val':val,'test':test}[split])
    name=pick([f'My name is {a}.',f'I am called {a}.',f'You may call me {a}.',f'I go by {a}.',f'My friends call me {a}.',f'Please remember that I am {a}.'],
              [f'The name I use is {a}.'],[f'For introductions, I use the name {a}.'])
    hobby=pick([f'I enjoy {act}.',f'I like {act}.',f'My hobby is {act}.',f'My favorite pastime is {act}.',f'I spend my leisure time on {act}.',f'The activity I prefer is {act}.',f'I usually spend my free time {act}.'],
               [f'One activity I enjoy is {act}.'],[f'My usual leisure activity happens to be {act}.'])
    meal=pick([f'My favorite food is {food}.',f'I prefer eating {food}.',f'The dish I like best is {food}.',f'When it comes to food I love {food}.',f'I like {food} more than other meals.'],
              [f'Among foods, I favor {food}.'],[f'The meal I would choose above the rest is {food}.'])
    qname=pick(['What is my name?','What do you call me?','Which name is mine?','Can you recall the name I gave you?','How would you address me?','What name did I introduce myself with?'],
               ['Can you remember the name I use?'],['What name should you use when referring to me?'])
    qact=pick(['What is my hobby?','Which activity do I enjoy?','What is my favorite pastime?','How do I usually spend my leisure time?','Which activity do I prefer?','What do I like to do for fun?'],
              ['Which leisure activity did I mention?'],['Can you recall what I do for enjoyment?'])
    qfood=pick(['What is my favorite food?','Which meal do I prefer?','What dish do I like best?','Do you know what I like to eat?','What food did I say I enjoyed most?','Which food is my preference?'],
               ['What dish would I prefer to eat?'],['Which food would I choose over the others?'])
    qself=pick(['What is your name?','Who are you?','What do I call you?','Which name belongs to you?','How may I address you?'],
               ['Can you recall your own name?'],['What name should I use when referring to you?'])
    if k==0:
        facts=[name,hobby];rng.shuffle(facts);initial=' '.join(facts)
        qa=(qname,f'Your name is {a}.');qb=(qact,f'You enjoy {act}.')
    elif k==1:
        own=pick([f'I live in {a}.',f'My home is {a}.',f'I am from {a}.',f'I reside in {a}.',f'{a} is my hometown.'],
                 [f'My residence is in {a}.'],[f'The town I call home is {a}.'])
        friend=pick([f'My friend lives in {b}.',f'My friend is from {b}.',f'My friend resides in {b}.',f'My friend calls {b} home.',f'{b} is my friend\'s hometown.'],
                    [f'My friend has a home in {b}.'],[f'The town my friend calls home is {b}.'])
        facts=[own,friend];rng.shuffle(facts);initial=' '.join(facts)
        qown=pick(['Where do I live?','Which town do I live in?','What is my hometown?','Where is my home?','Which place is my residence?'],
                  ['Where did I say I reside?'],['Which town belongs to my own address?'])
        qfriend=pick(['Where does my friend live?',"Which town is my friend's home?",'Where is my friend from?', "What is my friend's hometown?",'In which place does my friend reside?'],
                     ['Where did I say my friend resides?'],['Which town belongs to my friend rather than me?'])
        qa=(qown,f'You live in {a}.');qb=(qfriend,f'Your friend lives in {b}.')
    elif k==2:
        facts=[hobby,meal];rng.shuffle(facts);initial=' '.join(facts)
        qa=(qact,f'You enjoy {act}.');qb=(qfood,f'Your favorite food is {food}.')
    elif k==3:
        initial=pick([f'My friend is named {a}.',f'My friend goes by {a}.',f'I know someone named {a}; they are my friend.',f'My friend is called {a}.'],
                     [f'I have a friend whose name is {a}.'],[f'The name of a friend of mine is {a}.'])
        qfriend=pick(["What is my friend's name?",'Who is my friend?','What name does my friend use?','Can you recall the name of my friend?'],
                     ['Which name did I say my friend uses?'],['Can you identify the name I gave for my friend?'])
        revision=pick([f'Correction: my friend is named {b}.',f'I made a mistake. My friend is called {b}.',f'Actually my friend goes by {b}.',f'The correct name of my friend is {b}.'],
                      [f'I need to revise that: my friend is {b}.'],[f'The earlier name was incorrect; my friend uses {b}.'])
        qa=(qfriend,f'Your friend is named {a}.');qb=(revision+' '+qfriend,f'Your friend is named {b}.')
    else:
        # The same food question must be answered differently depending on evidence.
        known=rng.random()<.5
        facts=[name,meal if known else hobby];rng.shuffle(facts);initial=' '.join(facts)
        qa=(qself,'My name is Genesis.')
        qb=(qfood,f'Your favorite food is {food}.' if known else 'I do not know your favorite food.')
    if k!=3 and rng.random()<.5:qa,qb=qb,qa
    return dict(kind=k,turns=[(initial,'Thanks for sharing.'),qa,qb])

def episodes(names,split,seed,n):
    rng=random.Random(seed)
    return [episode(rng,names,split,i%5) for i in range(n)]
