"""Matched direct-answer and state-trace curricula; symbolic traces are supervised labels."""
import random,itertools,re
from prepare_dialogue_v14 import curriculum
from prepare_transfer_v15 import build
from prepare_dialogue_v6 import build as build6

def reasoning():
    groups=curriculum()
    prior=[r for g in groups+build6() for r in g]+build()
    used={w.casefold() for r in prior for w in re.findall(r'[A-Za-z]+',r['prompt']+' '+r['expected'])}
    names=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou') if ''.join(x) not in used]
    rng=random.Random(1601);rng.shuffle(names)
    assert len(names)>=90
    direct=[]; traced=[]; test=[]; trace_test=[]
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    def row(q,a,c):return dict(prompt='Human: '+q+'\nGenesis:',expected=a,category=c)
    for pool,is_test in [(names[:60],False),(names[60:90],True)]:
        for i,a in enumerate(pool):
            b=pool[(i+7)%len(pool)];c=pool[(i+19)%len(pool)]
            for obj in objects:
                for hops in [1,2]:
                    if hops==1:
                        q=f'{a} owns a {obj}. {a} gives the {obj} to {b}. Who owns the {obj} now?'
                        trace=f'State: {a}, then {b}. Answer: {b}.'
                        final=b+'.'
                    else:
                        q=f'{a} owns a {obj}. {a} gives it to {b}. {b} gives it to {c}. Who owns the {obj} now?'
                        trace=f'State: {a}, then {b}, then {c}. Answer: {c}.'
                        final=c+'.'
                    cat='one_hop' if hops==1 else 'two_hop'
                    if is_test:
                        test.append(row(q,final,cat))
                        trace_test.append(row(q+' Show the state changes.',trace,cat))
                    else:
                        # Both arms receive identical situations and final labels.
                        direct.append(row(q,final,cat))
                        traced.append(row(q,final,cat))
                        direct.append(row(q+' Show the state changes.',final,cat))
                        traced.append(row(q+' Show the state changes.',trace,cat))
    forbidden={r['prompt'] for r in prior+test+trace_test}
    assert not forbidden & {r['prompt'] for r in direct+traced}
    assert len(direct)==len(traced)
    return direct,traced,test,trace_test
