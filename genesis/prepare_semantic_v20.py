"""V20 independent semantic and uncertainty assessment, separate from training."""
import random,json,re,itertools
from prepare_dialogue_v14 import curriculum
from prepare_reasoning_v16 import reasoning
from prepare_transfer_v15 import build

def probes():
    prior=[r for g in curriculum()+reasoning() for r in g]+build()
    used={w.casefold() for r in prior for w in re.findall(r'[A-Za-z]+',r['prompt']+' '+r['expected'])}
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou') if ''.join(x) not in used]
    rng=random.Random(2001);rng.shuffle(pool)
    assert len(pool)>=48
    rows=[]
    def add(q,a,c):rows.append(dict(prompt='Human: '+q+'\nGenesis:',expected=a,category=c))
    objects=['coin','ring','stone','bell','key','box']
    for i,a in enumerate(pool[:48]):
        b=pool[(i+13)%48];c=pool[(i+29)%48]
        x,y=rng.sample(objects,2)
        add(f'{a} keeps a {x}. {b} keeps a {y}. {a} hands the {x} to {c}. Who now has the {x}?',c+'.','rephrased_transfer')
        add(f'{a} keeps a {x}. {b} keeps a {y}. {a} hands the {x} to {c}. Who still has the {y}?',b+'.','irrelevant_change')
        add(f'{a} keeps a {x}. {b} keeps a {y}. Who has the {x}?',a+'.','known')
        add(f'{a} keeps a {x}. {b} keeps a {y}. Who has the missing notebook?', 'I do not know.','unknown')
        add(f'{a} said the {x} was blue, but later corrected it to red. What color is it?', 'Red.','belief_revision')
        add(f'{a} keeps a {x}. {a} lends it to {b}. {b} returns it to {a}. Who has it now?',a+'.','return_cycle')
    assert not {r['prompt'] for r in prior}&{r['prompt'] for r in rows}
    assert len(rows)==len({r['prompt'] for r in rows})
    rng.shuffle(rows)
    return rows

if __name__=='__main__':print(json.dumps(probes(),indent=2))
