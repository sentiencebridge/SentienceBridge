"""Retain V93 question-directed voice alongside V95 explanation; no replacement."""
import torch,json
from train_directed_voice_v93 import train,predict,generate,target,ALL,split,HELD
def main():
    torch.set_num_threads(2)
    for seed in (9201,9202):
        m,c=train(seed);rows=[(*r,i) for r in ALL if split(r) for i in (0,1,2,3,5)];got=generate(m,rows)
        outcomes=[(i,predict(c,q)) for i,g in enumerate(HELD) for q in g]
        print(json.dumps(dict(protocol='integration-retention-v81',seed=seed,total=len(rows),exact=sum(a==target(*r) for a,r in zip(got,rows)),intent_total=len(outcomes),intent_correct=sum(i==j for i,j in outcomes),unsupported_accepted=sum(i==4 and j!=4 for i,j in outcomes),authority=False,caveat='Separate unchanged V93 model retrained with original seed; coexistence regression, not unified dialogue or saved weights.')),flush=True)
if __name__=='__main__':main()
