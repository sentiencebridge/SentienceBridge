"""Frozen retrieval challenge and learned action selection; no LM training."""
import json,random,sys,unittest
from pathlib import Path
import torch
from torch import nn
from local_chat import load,generate,format_request
from audit_retrieve_read import Retriever,vector
from audit_learned_correctness import fit

CAL=[
 (['The identifier I use is {}.','For leisure I am fond of {}.','My preferred dinner is {}.'],['What identifier do I use?','What am I fond of doing for leisure?','What is my preferred dinner?'],['How should I be addressed?','What keeps me occupied outside work?','What tastes best to me?']),
 (['My acquaintances know me as {}.','I often unwind by {}.','I would choose a plate of {}.'],['How do my acquaintances know me?','How do I unwind?','What plate would I choose?'],['What should appear on my name tag?','What is my hobby?','What do I like eating?'])]
TEST=[
 (['My formal designation is {}.','I relax in the evenings by {}.','I am fond of the flavor of {}.'],['What is my formal designation?','How do I relax in the evenings?','What flavor am I fond of?'],['What should people call me?','Which pastime do I enjoy?','Which meal would I order?']),
 (['The name I go by is {}.','A pursuit I take pleasure in is {}.','Of everything on offer I favor {}.'],['What name do I go by?','What pursuit do I take pleasure in?','What do I favor on offer?'],['How am I identified?','How do I spend my spare hours?','What would I like to eat?']),
 (['I introduce myself as {}.','When not working I find joy in {}.','At mealtimes I tend toward {}.'],['How do I introduce myself?','What brings me joy when not working?','What do I tend toward at mealtimes?'],['Which name is mine?','What is my recreational activity?','Which food is my preference?'])]
VALUES_CAL=[['Mero Sali','Lavi Pano','Koru Vemi','Tani Bero'],['restoring old bikes','painting garden walls','playing wooden flute','reading travel journals'],['spicy white beans','roasted yellow peppers','grilled herb fish','sweet cherry cake']]
VALUES_TEST=[['Vori Dema','Peli Naru','Feno Rami','Jalo Seki','Nori Paku','Beni Talu'],['making wool scarves','growing white roses','repairing brass lanterns','sketching city streets','reading music scores','weaving reed mats'],['fresh apple salad','spiced lentil stew','baked garlic bread','grilled red peppers','roasted sweet squash','lemon rice pudding']]
DISTRACTORS=[['My friend uses the name {}.','My neighbor spends spare hours {}.','My friend prefers to eat {}.'],['My friend should be addressed as {}.','My neighbor enjoys the recreational activity of {}.','My friend would order the meal {}.']]
def rows(seed,n,styles,values):
    rng=random.Random(seed);out=[]
    for i in range(n):
        v=[rng.choice(a) for a in values];f,direct,para=styles[i%len(styles)]
        facts=[f[j].format(v[j]) for j in range(3)]
        order=list(range(3));rng.shuffle(order)
        for j in range(3):
            expected=[f'Your name is {v[0]}.',f'You enjoy {v[1]}.',f'Your favorite food is {v[2]}.'][j]
            base=[facts[k] for k in order]
            for kind,q in [('direct',direct[j]),('paraphrase',para[j]),('distractor',para[j])]:
                sentences=base[:]
                if kind=='distractor':
                    alt=rng.choice([x for x in values[j] if x!=v[j]])
                    sentences.insert(rng.randrange(4),DISTRACTORS[i%2][j].format(alt))
                out.append(dict(scene=i,kind=kind,question=q,sentences=sentences,support=sentences.index(facts[j]),expected=expected))
    return out
ARMS=['full','lexical','learned','fusion']
def scores(retriever,r):
    q=vector(r['question']);p=torch.stack([vector(s) for s in r['sentences']])
    with torch.no_grad():
        lex=(p*q).sum(-1);dense=retriever(q[None],p[None])[0]
    li=int(lex.argmax());di=int(dense.argmax())
    # Normalize scores before combining; this is a predeclared equal-weight baseline.
    z=lambda x:(x-x.mean())/x.std(unbiased=False).clamp_min(.001)
    fi=int((z(lex)+z(dense)).argmax())
    a=lex.topk(2).values;b=dense.topk(2).values
    x=[float(a[0]),float(a[0]-a[1]),float(b[0]),float(b[0]-b[1]),float(li==di),len(r['sentences'])/4.]
    return x,dict(lexical=li,learned=di,fusion=fi)
def choose(probs,abstain=False):
    j=int(probs.argmax())
    return None if abstain and float(probs[j])<=.51 else ARMS[j]
class Tests(unittest.TestCase):
    def test_rows(self):
        a=rows(1,6,CAL,VALUES_CAL);b=rows(2,6,TEST,VALUES_TEST)
        self.assertEqual(len(a),54)
        self.assertFalse({r['question'] for r in a}&{r['question'] for r in b})
        self.assertTrue(all(len(r['sentences'])==(4 if r['kind']=='distractor' else 3) for r in b))
    def test_choose(self):
        self.assertEqual(choose(torch.tensor([.1,.7,.5,.2]),True),'lexical')
        self.assertIsNone(choose(torch.tensor([.1,.5,.4,.2]),True))
def main(root,retriever_root,out):
    root,retriever_root,out=map(Path,(root,retriever_root,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    m,t=load(next(root.rglob('control_contextual_query.pt')),next(root.rglob('tokenizer.json')))
    retriever=Retriever();retriever.load_state_dict(torch.load(next(retriever_root.rglob('retriever.pt')),map_location='cpu',weights_only=True));retriever.eval()
    def collect(rs):
        data=[]
        for r in rs:
            x,selected=scores(retriever,r)
            result={}
            for arm in ARMS+['oracle']:
                idx=r['support'] if arm=='oracle' else selected.get(arm)
                ctx=' '.join(r['sentences']) if idx is None else r['sentences'][idx]
                a=generate(m,t,format_request(ctx,r['question']))
                result[arm]=dict(answer=a['answer'],selected=idx,correct=a['answer'].casefold()==r['expected'].casefold())
            data.append(dict(r,x=x,results=result))
        return data
    calibration=collect(rows(330031,18,CAL,VALUES_CAL));test=collect(rows(330041,24,TEST,VALUES_TEST))
    x=torch.tensor([r['x'] for r in calibration])
    heads=[fit(x,torch.tensor([float(r['results'][arm]['correct']) for r in calibration])) for arm in ARMS]
    for r in test:
        p=torch.stack([h(torch.tensor([r['x']]))[0] for h in heads])
        r['predicted_correctness']={a:float(v) for a,v in zip(ARMS,p)}
        for policy in ('adaptive','selective'):
            arm=choose(p,policy=='selective')
            r['results'][policy]=dict(r['results'][arm],action=arm) if arm else dict(answer=None,selected=None,correct=False,action='abstain')
    def summarize(rs,arm):
        rr=[r['results'][arm] for r in rs];n=sum(v['answer'] is not None for v in rr);hit=sum(v['correct'] for v in rr)
        return dict(total=len(rr),answered=n,correct=hit,answered_accuracy=hit/n if n else None,utility=hit-(n-hit)-.02*n,retrieval_correct=sum(v['selected']==r['support'] for r,v in zip(rs,rr) if v['selected'] is not None),abstained=len(rr)-n)
    arms=ARMS+['oracle','adaptive','selective']
    report=dict(protocol='genesis-retrieval-challenge-v1',calibration=len(calibration),test=len(test),overall={a:summarize(test,a) for a in arms},by_kind={k:{a:summarize([r for r in test if r['kind']==k],a) for a in arms} for k in ('direct','paraphrase','distractor')},examples=[r for r in test if r['kind']=='distractor'][:3],caveat='Frozen Genesis and learned retriever; fresh synthetic calibration and test wording/value families for this experiment, not exhaustive audit of all older training. Direct, semantic paraphrase and extra same-type other-person distractor cases. Adaptive action heads fit only on calibration outcomes; test inference action selection uses lexical/neural retrieval scores, not generated answer or gold support. One generator call per answered policy, predeclared utility correct +1 wrong -1 cost .02. Oracle is diagnostic. No broad language or deployment claim.')
    print(json.dumps(report),flush=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2));(out/'records.json').write_text(json.dumps(dict(calibration=calibration,test=test),indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
