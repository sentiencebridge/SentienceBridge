import json,sys,copy,torch
import train_directed_voice_v93 as voice
import train_composed_voice_v95 as explain
from dialogue_voice_v96 import Dialogue
def main(path):
    torch.set_num_threads(2);records=[json.loads(l) for l in open(path)]
    for seed in (9201,9202):
        m,c=voice.train(seed);e=explain.train(seed+200);d=Dialogue(m,c,e);count=correct=0;samples=[]
        def check(case,q,expected):
            nonlocal count,correct
            got=d.answer(case,q);count+=1;ok=(got['answer']==expected and got['authority'] is False)
            correct+=ok
            if len(samples)<8 or not ok and len(samples)<16:samples.append(dict(question=q,expected=expected,actual=got['answer']))
        for i,r in enumerate(records[:32]):
            case=dict(id=f'case-{i}',revision=1,kind='decision',data=r);expected=explain.target(explain.encode_record(r['record']))
            d.clear();check(case,'why',None);check(case,'what is the assessment',expected);check(case,'why is that',expected);check(case,'say that again',expected)
            changed={**case,'revision':2};check(changed,'again',None);check(changed,'why',None);check(changed,'why did you reach that conclusion',expected)
            bad=copy.deepcopy(changed);bad['data']['record']['accepted']=not bad['data']['record']['accepted'];check(bad,'again',None);check(changed,'again',None)
            check(changed,'what is the report password',None);check(changed,'again',None)
        legacy=[r for r in voice.ALL if voice.split(r)]
        rows=[(*r,i) for r in legacy for i in (0,1,2,3,5)]
        retention=sum(x==voice.target(*r) for r,x in zip(rows,voice.generate(m,rows)))
        for i,r in enumerate(legacy[:24]):
            case=dict(id=f'legacy-{i}',revision=1,kind='legacy',data=list(r));check(case,'what is the assessment',voice.target(*r,0));check(case,'why',voice.target(*r,5));check(case,'which reports are disputed',voice.target(*r,1));check(case,'repeat that',voice.target(*r,1));check(case,'what should be checked next',voice.target(*r,2));check(case,'summarize everything',voice.target(*r,3))
        intents=[(i,voice.predict(c,q)) for i,g in enumerate(voice.HELD) for q in g]
        print(json.dumps(dict(protocol='integration-dialogue-v82',seed=seed,total=count,correct=correct,retention_total=len(rows),retention_correct=retention,intent_correct=sum(i==p for i,p in intents),intent_total=len(intents),unsupported_accepted=sum(i==4 and p!=4 for i,p in intents),samples=samples,authority=False,caveat='Scripted state, synthetic decision records and legacy field cases kept separate; no live reasoning, no durable personal memory, no external model.')),flush=True)
        assert correct==count and retention==len(rows)
if __name__=='__main__':main(sys.argv[1])
