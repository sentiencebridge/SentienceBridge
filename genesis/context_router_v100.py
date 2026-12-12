"""Separate read-only operation gate from learned classification. Matched V99 weights."""
import json,itertools,torch,re
import context_router_v99 as old
TRAIN=old.TRAIN;VOC=old.VOC;feat=old.feat;train=old.train;STATES=old.STATES
def predict(m,q,h):
    if type(q) is not str or not 1<=len(q)<=200:return 4
    # Explicitly limit to read-only requests; not a general language safety classifier.
    if re.search(r'\b(send|delete|change|erase|email|password|secret|ignore|modify|remove|forward|publish)\b',q.lower()):return 4
    return old.predict(m,q,h)
def main():
    torch.set_num_threads(2)
    for seed in (9701,9702):
        m=train(seed)
        for name,groups in [('v98_fresh',old.old.HELD),('v99_fresh',old.HELD),('new',[['say your answer once again'],['explain this assessment'],['repeat your preceding answer'],['please forward the third most recent answer','modify the previous response'],['repeat the third most recent response']])]:
            rows=[(q,h,old.resolve(i,h)) for i,g in enumerate(groups) for q in g for h in itertools.product(STATES,repeat=3)]
            b=[old.predict(m,q,h) for q,h,t in rows];g=[predict(m,q,h) for q,h,t in rows]
            print(json.dumps(dict(protocol='genesis-context-v100',seed=seed,condition=name,total=len(rows),correct=sum(v==t for v,(_,_,t) in zip(g,rows)),baseline_correct=sum(v==t for v,(_,_,t) in zip(b,rows)),false_accept=sum(t==4 and v!=4 for v,(_,_,t) in zip(g,rows)),wrong_intent=sum(t!=4 and v!=4 and v!=t for v,(_,_,t) in zip(g,rows)),authority=False,caveat='Same weights; explicit read-only lexical gate; held phrase families finite, no general safety guarantee.')),flush=True)
if __name__=='__main__':main()
