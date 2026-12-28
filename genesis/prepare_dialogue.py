"""Prepare a small, transparent conversation curriculum without pretrained models.

This synthetic dataset is for pipeline testing, not a claim of general dialogue ability.
"""
import argparse
import json
import random
from pathlib import Path

TRAIN_NAMES=["Ada","Mira","Nico","Lena","Omar","Tara","Jules","Iris"]
VAL_NAMES=["Zora","Bryn"]
TEMPLATES=[
    ("Hello.","Hello!"),
    ("Hi.","Hi!"),
    ("Good morning.","Good morning!"),
    ("What is your name?","My name is Genesis."),
    ("Who are you?","I am Genesis, an experimental language model."),
    ("What can you do?","I can practice answering questions."),
    ("Are you a human?","No, I am a computer model."),
    ("What is two plus two?","Four."),
    ("What is one plus one?","Two."),
    ("Say thank you.","Thank you."),
    ("What color is grass?","Grass is usually green."),
    ("What color is the sky on a clear day?","The sky is blue."),
]
def render(question,answer):
    return "Human: "+question+"\nGenesis: "+answer+"\n<end>\n"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42)
    train=[render(q,ans) for q,ans in TEMPLATES]
    val=[render(q,ans) for q,ans in TEMPLATES]
    for name in TRAIN_NAMES:
        train.extend([render("My name is "+name+". What is my name?","Your name is "+name+"."),
                      render("Remember my name: "+name+". What is my name?","Your name is "+name+".")])
    for name in VAL_NAMES:
        val.extend([render("My name is "+name+". What is my name?","Your name is "+name+"."),
                    render("Remember my name: "+name+". What is my name?","Your name is "+name+".")])
    rng.shuffle(train);rng.shuffle(val)
    (out/"train.txt").write_text("".join(train)*100)
    (out/"validation.txt").write_text("".join(val)*10)
    (out/"dialogue_manifest.json").write_text(json.dumps({
        "source":"Original hand-authored synthetic conversation curriculum",
        "training_names":TRAIN_NAMES,"heldout_names":VAL_NAMES,
        "limitation":"Shared template answers in both splits; validation only tests name generalization, not unseen topics."
    },indent=2)+"\n")
if __name__=="__main__":main()
