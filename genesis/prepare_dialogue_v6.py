"""Original synthetic curriculum with disjoint names and held-out combinations."""
import argparse, json, random, itertools
from pathlib import Path
def build():
    rng=random.Random(42)
    train=[]; test=[]
    def add(dst,q,a,category):
        dst.append(dict(prompt=q+"\nGenesis:",expected=a,category=category))
    names=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    rng.shuffle(names)
    for group,dst in [(names[:240],train),(names[240:280],test)]:
        for n in group:
            for q in [f"Human: My name is {n}. What is my name?",f"Human: I am {n}. Who am I?",f"Human: Remember my name: {n}. What name did I give?"]:
                add(dst,q,f"Your name is {n}.","name")
            add(dst,f"Human: My name is {n}.\nGenesis: Hello!\n<end>\nHuman: What is my name?",f"Your name is {n}.","multiturn")
    for a,b in itertools.product(range(21),repeat=2):
        dst=test if (a+b*3)%11==0 else train
        for q in [f"Human: What is {a} plus {b}?",f"Human: Add {a} and {b}."]:
            add(dst,q,f"{a+b}.","arithmetic")
    objects=['ball','cup','book','box','chair','kite','bag','car','hat','lamp']
    colors=['red','blue','green','yellow','white','black','orange','purple']
    for i,obj in enumerate(objects):
        for j,c in enumerate(colors):
            dst=test if (i+j)%7==0 else train
            add(dst,f"Human: The {obj} is {c}. What color is the {obj}?",c.capitalize()+".","attribute")
    for q,a in [('What is your name?','My name is Genesis.'),('Are you human?','No, I am a computer model.'),('Hello.','Hello!')]:
        add(train,'Human: '+q,a,'identity')
    rng.shuffle(train);rng.shuffle(test)
    assert not {x['prompt'] for x in train}&{x['prompt'] for x in test}
    return train,test
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    d=Path(a.out);d.mkdir(parents=True,exist_ok=True)
    train,test=build()
    for name,rows in [('train',train),('validation',test)]:
        (d/(name+'.txt')).write_text(''.join(x['prompt']+' '+x['expected']+'\n<end>\n' for x in rows))
    (d/'heldout_probes.json').write_text(json.dumps(test,indent=2))
    print(json.dumps({'train':len(train),'heldout':len(test)}))
if __name__=='__main__':main()
