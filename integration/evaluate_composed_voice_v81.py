"""Offline evaluation of actual experimental Cognitive Lab rule records."""
import json,sys,collections,torch
from train_composed_voice_v95 import train,generate,target,encode_record,HELD
def expected(d):
    r,a,k=d['reports'],d['anchors'],d['record']['required']
    if k is None:return ('no_policy',None,False)
    if len(set(r))!=1:return ('disagreement',None,False)
    for i in range(k):
        if not a[i]['available']:return ('missing',i+1,False)
        if a[i]['value']!=r[0]:return ('conflict',i+1,False)
    return ('agreement',k,True)
def main(path):
    torch.set_num_threads(2);records=[json.loads(l) for l in open(path)];assert len(records)==256
    rows=[]
    for d in records:
        p=d['record'];assert (p['reason'],p['anchor'],p['accepted'])==expected(d)
        rows.append(encode_record(p))
    for seed in (9401,9402):
        m=train(seed);got=generate(m,rows);stats=collections.defaultdict(lambda:dict(total=0,correct=0,withheld=0))
        for r,g in zip(rows,got):
            t=stats['held_combination' if r in HELD else 'seen_combination'];t['total']+=1;t['correct']+=g==target(r);t['withheld']+=g!=target(r)
        print(json.dumps(dict(protocol='integration-explain-v81',seed=seed,stats=stats,samples=[dict(reason=d['record']['reason'],expected=target(r),actual=g) for d,r,g in zip(records,rows,got)][:8],authority=False,caveat='Same 256 synthetic records as V80; factorized neural generation, from actual extracted experimental Cognitive Lab decision rule, not production. Exact field validation withholds incorrect generation; not natural-language question routing or proof of world truth.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
