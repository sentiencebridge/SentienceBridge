"""Learn error prediction on separate synthetic scene groups, without tuning the LM."""
import json,random,sys,unittest
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from audit_value_transfer import VALUES

def scenes(seed,n,styles):
    rng=random.Random(seed);rows=[]
    for i in range(n):
        vals=[rng.choice(v) for v in VALUES]
        f,q=styles[i%len(styles)]
        facts=[f[j].format(vals[j]) for j in range(3)]
        order=list(range(3));rng.shuffle(order)
        for j in range(3):
            p=format_request(' '.join(facts[k] for k in order),q[j])
            alt=format_request(' '.join(facts[k] for k in reversed(order)),q[j])
            expected=[f'Your name is {vals[0]}.',f'You enjoy {vals[1]}.',f'Your favorite food is {vals[2]}.'][j]
            rows.append(dict(scene=i,prompt=p,alternate=alt,expected=expected))
    return rows
TRAIN=[
 (['My full name is {}.','I spend free hours {}.','I prefer eating {}.'],['What is my name?','What do I do for fun?','What food do I prefer?']),
 (['People call me {}.','For fun I like {}.','I often choose {} for dinner.'],['What do people call me?','How do I relax?','Which meal do I choose?']),
 (['My name on documents is {}.','My leisure activity is {}.','I like the meal {}.'],['Which name is mine?','What is my leisure activity?','What meal do I like?'])]
VALID=[
 (['My given identification is {}.','To unwind I spend time {}.','At dinner I favor {}.'],['How should you address me?','How do I unwind?','What would I order for dinner?'])]
TEST=[
 (['I introduce myself by saying {}.','An activity I find rewarding is {}.','On a menu my first choice would be {}.'],['What should go on my name tag?','Which activity do I find rewarding?','Which menu item would I pick?']),
 (['The name I answer to is {}.','Outside working hours I am often {}.','I am fond of the taste of {}.'],['Which name do I respond to?','What occupies my time away from work?','What tastes good to me?'])]
def features(a,b):
    return [a['mean_logp'],a['min_logp'],a['min_margin'],float(a['stopped']),a['tokens']/24.,float(a['answer'].casefold()==b['answer'].casefold()),b['mean_logp'],b['min_logp'],b['min_margin']]
def fit(x,y):
    mean=x.mean(0);std=x.std(0).clamp_min(.001);z=(x-mean)/std
    w=torch.zeros(x.shape[1],requires_grad=True);b=torch.zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([w,b],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(z@w+b,y)+.05*w.square().sum();loss.backward();return loss
    opt.step(closure)
    return lambda v:torch.sigmoid((v-mean)/std@w.detach()+b.detach())
def select_threshold(p,y):
    candidates=[]
    for t in sorted(set(p.tolist())):
        mask=p>=t;n=int(mask.sum())
        if n>=10 and float(y[mask].mean())>=.9:candidates.append((n,t))
    return max(candidates)[1] if candidates else None
def report(p,y,t):
    mask=p>=t if t is not None else torch.zeros_like(y,dtype=torch.bool)
    n=int(mask.sum())
    return dict(total=len(y),answered=n,correct=int(y[mask].sum()),accuracy=float(y[mask].mean()) if n else None,brier=float(((p-y)**2).mean()))
class Tests(unittest.TestCase):
    def test_splits(self):
        a=scenes(310031,12,TRAIN);b=scenes(310037,12,VALID);c=scenes(310041,12,TEST)
        self.assertEqual(len(a),36);self.assertFalse({r['prompt'] for r in a}&{r['prompt'] for r in b+c})
    def test_threshold(self):
        self.assertIsNone(select_threshold(torch.ones(12),torch.zeros(12)))
        self.assertEqual(select_threshold(torch.ones(12),torch.ones(12)),1.)
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,t=load(next(root.rglob('control_contextual_query.pt')),next(root.rglob('tokenizer.json')))
    splits={}
    for name,seed,n,style in [('train',310031,48,TRAIN),('valid',310037,24,VALID),('test',310041,48,TEST)]:
        records=[]
        for r in scenes(seed,n,style):
            a=generate(m,t,r['prompt']);b=generate(m,t,r['alternate'])
            records.append(dict(r,answer=a['answer'],alternate_answer=b['answer'],x=features(a,b),correct=a['answer'].casefold()==r['expected'].casefold()))
        splits[name]=(torch.tensor([r['x'] for r in records]),torch.tensor([float(r['correct']) for r in records]),records)
    results={}
    for arm,width in [('confidence',5),('agreement',9)]:
        x,y,_=splits['train'];predict=fit(x[:,:width],y)
        vx,vy,_=splits['valid'];vp=predict(vx[:,:width]);th=select_threshold(vp,vy)
        tx,ty,records=splits['test'];tp=predict(tx[:,:width])
        results[arm]=dict(threshold=th,validation=report(vp,vy,th),test=report(tp,ty,th),examples=[dict(r,estimated_correctness=float(p)) for r,p in zip(records,tp) if not r['correct']][:3])
    result=dict(protocol='genesis-learned-correctness-v1',results=results,raw_test_correct=int(splits['test'][1].sum()),raw_test_total=len(splits['test'][1]),caveat='Frozen ordinary contextual-query control checkpoint; separate scene seeds and wording families for train/validation/test but same value pools from previous audit, no broad language generalization. Both arms learn regularized logistic correctness predictors; second adds reordered-context generation agreement. No expected answers or scene labels used as inference features. Threshold selected on validation only; no production change.')
    print(json.dumps(result),flush=True);(out/'summary.json').write_text(json.dumps(result,indent=2));(out/'records.json').write_text(json.dumps({k:v[2] for k,v in splits.items()},indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
