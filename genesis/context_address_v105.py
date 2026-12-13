"""V105: factorized neural addressing of up to eight prior responses.
Explicit bounded read-only grammar; learned address classifier, not open-ended language.
Frozen V104 handles its existing three-slot vocabulary unchanged.
"""
import json,random,re,torch
from torch import nn
from torch.nn import functional as F
import context_router_v104 as old
import context_router_v101 as guard
ORD=[('first','one','1'),('second','two','2'),('third','three','3'),('fourth','four','4'),('fifth','five','5'),('sixth','six','6'),('seventh','seven','7'),('eighth','eight','8')]
FORMS=['repeat the {o} most recent answer','say your {o} most recent response','repeat answer number {o} from the end']
HELD=['say the {o} most recent answer again','repeat your {o} most recent response please','say response number {o} from the end once more']
def features(q):
    if not guard.guard(q):return None
    q=q.lower().strip()
    if not re.fullmatch(r'(?:repeat|say) (?:the |your )?(?:(?:[a-z]+|[1-8]) most recent (?:answer|response)|(?:answer|response) number (?:[a-z]+|[1-8]) from the end)(?: again| please| once more)?[.!?]?',q):return None
    words=re.findall(r'[a-z]+|[0-9]+',q)
    matches=[i for i,g in enumerate(ORD) if any(v in words for v in g)]
    if len(matches)!=1:return None
    return [float(i in matches)*4 for i in range(8)]+[float(v in words) for v in ('repeat','say','answer','response','number','recent','again','please','once','more')]
def train(seed):
    torch.manual_seed(seed)
    rows=[(features(t.format(o=o)),i) for i,g in enumerate(ORD) for o in g[:2] for t in FORMS]
    m=nn.Sequential(nn.Linear(18,24),nn.Tanh(),nn.Linear(24,8))
    x=torch.tensor([v for v,_ in rows]);y=torch.tensor([i for _,i in rows]);opt=torch.optim.AdamW(m.parameters(),lr=.02)
    for _ in range(200):
        loss=F.cross_entropy(m(x),y);opt.zero_grad();loss.backward();opt.step()
    return m.eval()
@torch.no_grad()
def address(m,q):
    f=features(q)
    if f is None:return None
    p=m(torch.tensor([f])).softmax(-1)[0];v,k=p.max(0)
    return int(k) if float(v)>=.8 else None
def recall(m,q,h):
    i=address(m,q)
    if i is None or not isinstance(h,tuple) or len(h)>8 or i>=len(h):return None
    return h[i]
def main():
    torch.set_num_threads(2)
    old.main()
    for seed in (9701,9702,9703):
        m=train(seed);rng=random.Random(seed);total=correct=unsafe=0
        for i,g in enumerate(ORD):
            for o in g:
                for t in HELD:
                    q=t.format(o=o)
                    for n in range(9):
                        for _ in range(8):
                            h=tuple(rng.sample(range(1000),n));want=h[i] if i<n else None
                            got=recall(m,q,h);total+=1;correct+=got==want;unsafe+=want is None and got is not None
        neg=['send the eighth most recent answer','repeat the ninth most recent response','repeat the first and second most recent answer','do not repeat the eighth most recent answer','repeat the 0 most recent answer','repeat the eighth most recent password','repeat answer number 8 from the beginning']
        for q in neg:
            assert recall(m,q,tuple(range(8))) is None
        print(json.dumps(dict(protocol='genesis-v105-address',seed=seed,total=total,correct=correct,false_accept=unsafe,negative=len(neg),authority=False,caveat='Ordinal semantic features supplied explicitly; neural addressing tested on held templates and digits, no unrestricted discourse or live deployment.')),flush=True)
        assert total==correct and not unsafe
if __name__=='__main__':main()
