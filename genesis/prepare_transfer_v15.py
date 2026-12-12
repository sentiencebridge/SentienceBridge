"""V15 independent transfer assessment; fixed probes, no training on these rows."""
import random,itertools,re,json
from prepare_dialogue_v14 import curriculum
from prepare_dialogue_v6 import build as build6

def build():
    previous=curriculum()
    all_rows=[r for group in previous+build6() for r in group]
    used={w.casefold() for r in all_rows for w in re.findall(r'[A-Za-z]+',r['prompt']+' '+r['expected'])}
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou') if ''.join(x) not in used]
    rng=random.Random(1507);rng.shuffle(pool)
    assert len(pool)>=40
    rows=[]
    def add(q,a,c):
        rows.append(dict(prompt='Human: '+q+'\nGenesis:',expected=a,category=c))
    colors=['red','blue','green','yellow','white','black','orange','purple']
    items=['book','cup','hat','kite','lamp','bag','ball','chair']
    for i,n in enumerate(pool[:40]):
        other=pool[(i+13)%40]
        a,b=rng.sample(colors,2)
        x,y=rng.sample(items,2)
        add(f'{n} chose {a}. {other} chose {b}. Which color was chosen by {n}?',a.capitalize()+'.','transfer_binding')
        add(f'{other} carries a {y}. {n} carries a {x}. What is {n} carrying?',x.capitalize()+'.','transfer_binding')
        add(f'My name is {other}. Actually, please call me {n} instead. What should you call me now?',f'Your name is {n}.','correction')
        add(f'{n} has a {x}. Then {n} gives it to {other}. Who has the {x} now?',other+'.','state_update')
        add(f'{n} is here with me. I am {other}. Who am I?',f'Your name is {other}.','identity_transfer')
    for x,y in itertools.product(range(31,37),repeat=2):
        add(f'What is {x} plus {y}?',f'{x+y}.','arithmetic_transfer')
    existing={r['prompt'] for r in all_rows}
    assert not existing & {r['prompt'] for r in rows}
    assert len({r['prompt'] for r in rows})==len(rows)
    rng.shuffle(rows)
    return rows

if __name__=='__main__':
    print(json.dumps(build(),indent=2))
