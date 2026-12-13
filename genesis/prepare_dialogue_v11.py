"""V11 compositional dialogue extension with independent name and wording splits."""
import random,itertools,re
from train_v9 import curriculum as previous
from prepare_dialogue_v6 import build as build6

def curriculum():
    train,old_test,regression=previous()
    old6,test6=build6()
    used={w.casefold() for r in train+old_test+regression+old6+test6 for w in re.findall(r'[A-Za-z]+',r['prompt']+' '+r['expected'])}
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou') if ''.join(x) not in used]
    rng=random.Random(1127)
    rng.shuffle(pool)
    assert len(pool)>=160
    colors=['red','blue','green','yellow','white','black','orange','purple']
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    new_test=[]
    def add(dst,q,a,c):
        dst.append(dict(prompt='Human: '+q+'\nGenesis:',expected=a,category=c))
    for names,dst in [(pool[:100],train),(pool[100:160],new_test)]:
        for i,a in enumerate(names):
            b=names[(i+13)%len(names)]
            c=names[(i+29)%len(names)]
            for _ in range(3):
                x,y,z=rng.sample(colors,3)
                p,q,r=rng.sample(objects,3)
                for n,col,obj in [(a,x,p),(b,y,q),(c,z,r)]:
                    if dst is train:
                        for prefix,question in [
                            (f'{a} likes {x}. {b} likes {y}. {c} likes {z}.',f'What color does {n} like?'),
                            (f'{a} prefers {x}, {b} prefers {y}, and {c} prefers {z}.',f"Tell me {n}'s favorite color."),
                            (f'{c} likes {z}. {a} likes {x}. {b} likes {y}.',f'Which color does {n} prefer?')]:
                            add(dst,prefix+' '+question,col.capitalize()+'.','three_fact_binding')
                        add(dst,f'{a} has a {p}. {b} has a {q}. {c} has a {r}. What does {n} have?',obj.capitalize()+'.','object_binding')
                    else:
                        add(dst,f'{a} enjoys the color {x}; {b} enjoys {y}; {c} enjoys {z}. Which color is favored by {n}?',col.capitalize()+'.','three_fact_binding')
                        add(dst,f'{a} owns a {p}. {b} owns a {q}. {c} owns a {r}. Which item belongs to {n}?',obj.capitalize()+'.','object_binding')
            if dst is train:
                for q in [f'People know me as {a}. What should you call me?',f'The name I use is {a}. Please repeat my name.',f'Call me {a}, not {b}. What is my name?']:
                    add(dst,q,f'Your name is {a}.','varied_name')
            else:
                add(dst,f'Although my friend is {b}, I introduce myself as {a}. Which name is mine?',f'Your name is {a}.','varied_name')
    reserved={r['prompt'] for r in old_test+regression+new_test}
    assert not reserved & {r['prompt'] for r in train}
    rng.shuffle(train)
    return train,old_test,regression,new_test

if __name__=='__main__':
    import json
    a,b,c,d=curriculum()
    print(json.dumps(dict(train=len(a),old_test=len(b),regression=len(c),new_test=len(d))))
