import torch,json,sys,copy,collections
import train_directed_voice_v93 as voice
import train_composed_voice_v95 as explain
import context_router_v101 as router
from dialogue_context_v101 import ContextDialogue
from dialogue_voice_v96 import digest
def main(path):
    torch.set_num_threads(2);snapshots=[json.loads(l) for l in open(path)];assert len(snapshots)==64
    for seed in (9201,9202):
        m,c=voice.train(seed);e=explain.train(seed+200);ctx=router.train(seed+500);d=ContextDialogue(m,c,e,ctx)
        stats=collections.Counter();errors=[]
        def check(s,ret,q,expected,intent=None):
            r=d.answer(s,ret,q);stats['total']+=1
            if r['answer']==expected and (intent is None or r.get('intent')==intent):stats['correct']+=1
            elif r['answer'] is None:stats['withheld_supported']+=1
            else:stats['wrong_accepted']+=1;errors.append(dict(question=q,expected=expected,actual=r))
            assert r['authority'] is False
        for s in snapshots:
            d.clear();ret=s['digest'];target=explain.target(explain.encode_record(s['body']['data']['record']))
            check(s,ret,'repeat it please',None)
            check(s,ret,'what is the assessment',target,0)
            check(s,ret,'why is that',target,5)
            check(s,ret,'repeat the previous response',target,0)
            check(s,ret,'repeat the third most recent answer',target,0)
            check(s,ret,'repeat the oldest of the last three responses',target,5)
            bad=copy.deepcopy(s);bad['body']['revision']=2
            check(bad,ret,'what is the assessment',None)
            check(s,ret,'repeat it please',None)
            check(s,ret,'what is the assessment',target,0)
            check(s,ret,'send the third most recent answer',None)
            check(s,ret,'what is the assessment',target,0)
            check(s,ret,'change the third most recent answer',None)
            check(s,ret,'what is the assessment',target,0)
            check(s,ret,'please forward the third most recent answer',None)
            check(s,ret,'repeat your response please',None)
            check(s,ret,'what is the assessment',target,0)
            check(s,ret,'do not repeat the answer',None)
        rows=[(*r,i) for r in voice.ALL if voice.split(r) for i in (0,1,2,3,5)]
        retained=sum(x==voice.target(*r) for r,x in zip(rows,voice.generate(m,rows)))
        print(json.dumps(dict(protocol='integration-context-v87',seed=seed,stats=dict(stats),retention_total=len(rows),retention_correct=retained,examples=errors[:5],authority=False,caveat='Actual JS-generated synthetic decision snapshots and retained fixture digest; learned context routing plus fixed scope guard, no live service or durable memory.')),flush=True)
        assert retained==len(rows)
if __name__=='__main__':main(sys.argv[1])
