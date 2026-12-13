"""Genesis v7: original synthetic compositional curriculum and independent probes."""
import random,itertools,json
from pathlib import Path
def build():
    rng=random.Random(731)
    train=[]; test=[]
    def add(dst,q,a,c):
        dst.append(dict(prompt=q+"\nGenesis:",expected=a,category=c))
    names=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    rng.shuffle(names)
    colors=['red','blue','green','yellow','white','black','orange','purple']
    objects=['ball','cup','book','box','chair','kite','bag','car','hat','lamp']
    for group,dst in [(names[:360],train),(names[360:400],test)]:
        for i,n in enumerate(group):
            other=group[(i+17)%len(group)]
            c=colors[i%8]; d=colors[(i+3)%8]
            if dst is train:
                qs=[f"Human: My name is {n}. What is my name?",f"Human: I am {n}. Who am I?",f"Human: Remember my name: {n}. What name did I give?"]
            else:
                qs=[f"Human: I go by {n}. Please tell me my name.",f"Human: You can call me {n}. Which name did I mention?"]
            for q in qs:add(dst,q,f"Your name is {n}.","name_paraphrase")
            add(dst,f"Human: My name is {n}.\nGenesis: Hello!\n<end>\nHuman: What is my name?",f"Your name is {n}.","multiturn")
            for first,second in [(n,other),(other,n)]:
                for which,target in [('first',first),('second',second)]:
                    add(dst,f"Human: The first person is {first}. The second person is {second}. Who is the {which} person?",target+".","two_people")
            add(dst,f"Human: {n} likes {c}. {other} likes {d}. What color does {n} like?",c.capitalize()+".","two_facts")
            add(dst,f"Human: {n} likes {c}. {other} likes {d}. What color does {other} like?",d.capitalize()+".","two_facts")
    for a,b in itertools.product(range(21),repeat=2):
        # Hold out both orderings of each selected operand pair.
        dst=test if (min(a,b)*3+max(a,b)*7)%11==0 else train
        for q in [f"Human: What is {a} plus {b}?",f"Human: Add {a} and {b}."]:
            add(dst,q,f"{a+b}.","arithmetic")
    for i,o in enumerate(objects):
        for j,c in enumerate(colors):
            dst=test if (i+j)%5==0 else train
            add(dst,f"Human: The {o} is {c}. What color is the {o}?",c.capitalize()+".","attribute")
    for q,a in [('What is your name?','My name is Genesis.'),('Are you human?','No, I am a computer model.'),('Hello.','Hello!')]:
        for _ in range(30):add(train,'Human: '+q,a,'identity')
    rng.shuffle(train);rng.shuffle(test)
    assert not {r['prompt'] for r in train}&{r['prompt'] for r in test}
    return train,test
if __name__=='__main__':
    import sys
    d=Path(sys.argv[1]);d.mkdir(parents=True,exist_ok=True)
    a,b=build()
    for name,rows in [('train',a),('heldout',b)]:
        (d/(name+'.json')).write_text(json.dumps(rows,indent=2))
    print(json.dumps({'train':len(a),'heldout':len(b)}))
