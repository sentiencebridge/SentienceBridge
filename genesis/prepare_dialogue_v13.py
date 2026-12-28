"""Targeted v13 curriculum, with new entity splits and held-out arithmetic pairs."""
import itertools, random, re
from prepare_dialogue_v11 import curriculum as previous
from prepare_dialogue_v6 import build as build6

def curriculum():
    old,fresh,regression,composition=previous()
    a,b=build6()
    used={w.casefold() for r in old+fresh+regression+composition+a+b for w in re.findall(r'[A-Za-z]+',r['prompt']+' '+r['expected'])}
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou') if ''.join(x) not in used]
    rng=random.Random(1301)
    rng.shuffle(pool)
    assert len(pool)>=100
    extra=[];test=[]
    def add(dst,q,a,c):
        dst.append(dict(prompt='Human: '+q+'\nGenesis:',expected=a,category=c))
    colors=['red','blue','green','yellow','white','black','orange','purple']
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    for names,dst in [(pool[:70],extra),(pool[70:100],test)]:
        for i,n in enumerate(names):
            other=names[(i+11)%len(names)]
            third=names[(i+23)%len(names)]
            for _ in range(4):
                pairs=list(zip([n,other,third],rng.sample(colors,3),rng.sample(objects,3)))
                rng.shuffle(pairs)
                for person,col,obj in pairs:
                    prefix=' '.join(f'{p} likes {c} and owns a {o}.' for p,c,o in pairs)
                    if dst is extra:
                        add(dst,prefix+f' What color does {person} like?',col.capitalize()+'.','mixed_color')
                        add(dst,prefix+f' What does {person} own?',obj.capitalize()+'.','mixed_object')
                    else:
                        add(dst,prefix+f' Which color is {person} fond of?',col.capitalize()+'.','mixed_color')
                        add(dst,prefix+f' Which possession is {person} associated with?',obj.capitalize()+'.','mixed_object')
            if dst is extra:
                for q in [f'My friend is {other}. My name is {n}. Who am I?',f'I am {n}, and my friend is {other}. What is my name?',f'Although {other} is here, I am {n}. Tell me my name.']:
                    add(dst,q,f'Your name is {n}.','distractor')
            else:
                add(dst,f'{other} came with me. I introduce myself as {n}. Which name should you use for me?',f'Your name is {n}.','distractor')
    # Reserve unordered operand pairs absent from all previous arithmetic (0..20).
    for a,b in itertools.combinations_with_replacement(range(21,31),2):
        dst=test if (a*3+b*7)%5==0 else extra
        for x,y in sorted({(a,b),(b,a)}):
            add(dst,f'What is {x} plus {y}?',f'{x+y}.','new_arithmetic')
            add(dst,f'Add {x} and {y}.',f'{x+y}.','new_arithmetic')
    # Rehearse existing arithmetic without exposing any earlier held-out prompts.
    arithmetic=[r for r in old if r['category']=='arithmetic']
    assert arithmetic
    extra.extend(arithmetic*2)
    reserved={r['prompt'] for r in fresh+regression+composition+test}
    assert not reserved & {r['prompt'] for r in old+extra}
    rng.shuffle(extra);rng.shuffle(test)
    return old,extra,fresh,regression,composition,test
