"""Deterministic expanded Genesis curriculum; all data original and synthetic."""
import argparse, json, random
from pathlib import Path
TRAIN_NAMES=["Ada","Mira","Nico","Lena","Omar","Tara","Jules","Iris","Kira","Ravi","Sana","Theo"]
TEST_NAMES=["Zora","Bryn","Tavi","Esme"]
NUM=["zero","one","two","three","four","five","six","seven","eight","nine","ten"]
def build(seed=42):
    train=[("What is your name?","My name is Genesis."),("Tell me your name.","My name is Genesis."),("Are you a person?","No, I am a computer model."),("Are you human?","No, I am a computer model."),("Hi there.","Hello!"),("Hello.","Hello!"),("What color is a clear sky?","Blue."),("What color is grass?","Green.")]
    test=[("Could you tell me your name?","My name is Genesis."),("Are you a human being?","No, I am a computer model."),("Hey there.","Hello!"),("What color is a cloudless sky?","Blue.")]
    for n in TRAIN_NAMES:
        train.extend([("My name is "+n+". What is my name?","Your name is "+n+"."),("I am "+n+". Who am I?","You are "+n+"."),("Remember my name: "+n+". What is it?","Your name is "+n+".")])
    for n in TEST_NAMES:
        test.extend([("Hello, I am "+n+". Can you tell me my name?","Your name is "+n+"."),("Please recall this name: "+n+". What name did I give?","Your name is "+n+".")])
    for a in range(1,5):
        for b in range(1,5):
            answer=NUM[a+b].capitalize()+"."
            if a==3 and b==3:
                test.append(("Can you add three and three?",answer))
            else:
                train.extend([("What is "+NUM[a]+" plus "+NUM[b]+"?",answer),("Add "+NUM[a]+" and "+NUM[b]+".",answer)])
    random.Random(seed).shuffle(train)
    random.Random(seed+1).shuffle(test)
    assert not set(train)&set(test)
    return train,test
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--seed",type=int,default=42);a=p.parse_args()
    d=Path(a.out);d.mkdir(parents=True,exist_ok=True)
    train,test=build(a.seed)
    def render(q,a):return "Human: "+q+"\nGenesis: "+a+"\n<end>\n"
    (d/"train.txt").write_text("".join(render(*x) for x in train)*40)
    (d/"validation.txt").write_text("".join(render(*x) for x in test))
    (d/"heldout_probes.json").write_text(json.dumps([{"prompt":"Human: "+q+"\nGenesis:","expected":a,"question":q} for q,a in test],indent=2))
    (d/"manifest.json").write_text(json.dumps({"seed":a.seed,"train_unique":len(train),"heldout_unique":len(test),"heldout_names":TEST_NAMES,"caveat":"Synthetic small data; generalization not guaranteed."},indent=2))
if __name__=="__main__":main()
