import torch,json
import train_directed_voice_v93 as voice
import train_composed_voice_v95 as explain
from dialogue_voice_v96 import Dialogue
def main():
    torch.set_num_threads(2)
    for seed in (9201,9202):
        m,c=voice.train(seed);e=explain.train(seed+200);d=Dialogue(m,c,e)
        r={'reports':[1,1,1],'anchors':[{'available':True,'value':1} for _ in range(3)],'record':{'schema':'cognitive.decision.v46','required':2,'authority':False,'accepted':True,'reason':'agreement','anchor':2}}
        case=dict(id='case-one',revision=1,kind='decision',data=r);target=explain.target((4,2,2));legacy=dict(id='case-two',revision=1,kind='legacy',data=[0,3,1])
        steps=[(case,'why',None),(case,'what is the assessment',target),(case,'why',target),(case,'repeat that',target),(legacy,'repeat that',None),(legacy,'what is the assessment',voice.target(0,3,1,0)),(legacy,'why',voice.target(0,3,1,5)),(legacy,'which reports are disputed',voice.target(0,3,1,1)),(legacy,'repeat that',voice.target(0,3,1,1)),(legacy,'what is the report password',None),(legacy,'repeat that',None),(case,'why',None)]
        got=[d.answer(x,q)['answer'] for x,q,_ in steps];correct=sum(v==row[2] for row,v in zip(steps,got))
        print(json.dumps(dict(protocol='genesis-dialogue-v96',seed=seed,correct=correct,total=len(steps),examples=[dict(question=q,expected=a,actual=g) for (_,q,a),g in zip(steps,got)],authority=False,caveat='Separate V93/V95 weights retrained unchanged; bounded programmed case/intent memory, no general coreference or live service.')),flush=True)
        assert correct==len(steps)
if __name__=='__main__':main()
