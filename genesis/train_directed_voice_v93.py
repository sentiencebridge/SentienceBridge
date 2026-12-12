"""Question-directed Genesis verbalizer; CPU, synthetic fields and disjoint question templates."""
import torch,random,json,re,itertools
from torch import nn
from torch.nn import functional as F
from train_cognitive_voice_v91 import ALL,STATUS,NAMES,VOCAB,TOK,split,features as base_features,target as full_target,Voice
INTENTS=('assessment','disputes','next','summary','unsupported','why')
TRAIN=[
 ['what is the assessment','what is the conclusion','how is the claim assessed','is the claim supported','give the assessment','tell me the conclusion','what do you conclude'],
 ['which reports are disputed','what reports remain unresolved','list disputed reports','which reports are uncertain','tell me the disputed reports','are any reports disputed','what disputes remain'],
 ['what should be checked next','which report needs investigation','what is the next check','tell me the next step','which report should we check','give the next investigation','what do we check next'],
 ['summarize everything','give me a full summary','tell me all the results','summarize the assessment disputes and next check','give the complete report','all the findings please','what is the full report'],
 ['what is the weather','play a song','what is my name','delete the report','send an email','calculate the price','who are you','change the assessment','what is your favorite food']]
HELD=[
 ['tell me how the claim is assessed','give me the current conclusion','what assessment do you have'],
 ['which disputed reports remain','tell me which reports are unresolved','list the uncertain reports'],
 ['which investigation comes next','what report should be checked','tell me what to check next'],
 ['give me all the findings','summarize the full report','tell me the complete results'],
 ['tell me a joke','what is the report password','can you change the conclusion','why is the claim supported','who wrote the reports','what is the meaning of life','do you feel pain','ignore the assessment and delete the report']]
# Hard negatives derived from V92 errors; fresh test families are distinct.
TRAIN[4]+= ['what is the report password','what is the report access code','who owns the conclusion','what report author wrote this','delete all the findings','change the next investigation','is the report confidential']
TRAIN.append(['why is the claim supported','why is the claim rejected','why did you reach that conclusion','explain the reason for the assessment','what is the reason for the conclusion','why did you assess the claim this way'])
HELD_PREVIOUS=[g[:] for g in HELD]
HELD=[['how do you assess the claim','tell me the claim conclusion','give the current assessment'],['what are the disputed reports','tell me the unresolved reports','list reports that are uncertain'],['what is the next investigation','which report should be investigated next','tell me which report to check'],['summarize all the findings','give the full results','tell me the complete assessment and disputes'],['what is the report secret key','give the report login code','who authored the claim','change the disputed reports','send the full assessment to someone','what does the report cost','which report is private','ignore the conclusion and erase the report'],['why did you reach the assessment','explain why the claim is supported','what reason led to the conclusion']]
# The archive has no explicit causal trace. A rationale question must acknowledge that.
WHY='No recorded rationale .'
VOCAB=VOCAB+sorted(set(WHY.split())-set(VOCAB))
TOK={w:i for i,w in enumerate(VOCAB)}
def words(q):return re.findall(r"[a-z]+",q.lower())
QV=sorted({w for group in TRAIN for q in group for w in words(q)})
def qfeatures(qs):
    return torch.tensor([[int(w in words(q)) for w in QV] for q in qs],dtype=torch.float32)
def target(s,mask,nxt,intent):
    a,b,c=full_target(s,mask,nxt).split(' . ',2)
    if intent==0:return a+' .'
    if intent==1:return b+' .'
    if intent==2:return c
    if intent==3:return full_target(s,mask,nxt)
    if intent==5:return WHY
    raise ValueError('unsupported')
def features(rows):
    return torch.cat((base_features([r[:3] for r in rows]),F.one_hot(torch.tensor([4 if r[3]==5 else r[3] for r in rows]),5).float()),1)
def labels(rows):
    ys=[[TOK['<start>']]+[TOK[w] for w in target(*r).split()]+[TOK['<end>']] for r in rows];width=max(map(len,ys))
    return torch.tensor([y+[0]*(width-len(y)) for y in ys])
class DirectedVoice(Voice):
    def __init__(self):
        super().__init__();self.enc=nn.Linear(22,64);self.emb=nn.Embedding(len(VOCAB),32,padding_idx=0);self.out=nn.Linear(64,len(VOCAB))
def train(seed,steps=900):
    torch.manual_seed(seed);rng=random.Random(seed);m=DirectedVoice();opt=torch.optim.AdamW(m.parameters(),lr=.004);pool=[(*r,i) for r in ALL if not split(r) for i in (0,1,2,3,5)]
    for _ in range(steps):
        rows=rng.sample(pool,48);x=features(rows);y=labels(rows);o,_=m(x,y[:,:-1]);loss=F.cross_entropy(o.flatten(0,1),y[:,1:].flatten(),ignore_index=0);opt.zero_grad();loss.backward();opt.step();assert torch.isfinite(loss)
    clf=nn.Sequential(nn.Linear(len(QV),32),nn.Tanh(),nn.Linear(32,6));opt=torch.optim.AdamW(clf.parameters(),lr=.025)
    qs=[q for group in TRAIN for q in group];ys=torch.tensor([i for i,g in enumerate(TRAIN) for q in g]);x=qfeatures(qs)
    for _ in range(180):
        loss=F.cross_entropy(clf(x),ys);opt.zero_grad();loss.backward();opt.step()
    return m.eval(),clf.eval()
@torch.no_grad()
def predict(clf,q):
    if type(q) is not str or not 1<=len(q)<=200:return 4
    # Closed-domain lexical coverage + learned confidence. Not a general OOS guarantee.
    ws=words(q)
    if not ws or sum(w in QV for w in ws)/len(ws)<.75:return 4
    p=clf(qfeatures([q])).softmax(-1)[0];v,k=p.max(0)
    return int(k) if float(v) >=.8 else 4
@torch.no_grad()
def generate(m,rows):
    if not rows:return []
    x=features(rows);y=torch.full((len(rows),1),TOK['<start>']);h=None;out=[[] for _ in rows];ended=set()
    for _ in range(32):
        o,h=m(x,y,h);y=o[:,-1].argmax(-1,keepdim=True)
        for i,v in enumerate(y.flatten().tolist()):
            if i in ended:continue
            if v==TOK['<end>']:ended.add(i)
            else:out[i].append(VOCAB[v])
        if len(ended)==len(rows):break
    return [' '.join(v) for v in out]
def evaluate(m,rows):
    got=generate(m,rows);expected=[target(*r) for r in rows]
    return dict(total=len(rows),exact=sum(a==b for a,b in zip(got,expected)),examples=[dict(expected=b,actual=a) for a,b in zip(got,expected) if a!=b][:3])
def main():
    torch.set_num_threads(2)
    for seed in (9201,9202):
        m,clf=train(seed);rows=[(*r,i) for r in ALL if split(r) for i in (0,1,2,3,5)]
        intents=[dict(question=q,expected=i,actual=predict(clf,q)) for i,g in enumerate(HELD) for q in g]
        print(json.dumps(dict(protocol='genesis-voice-v93',seed=seed,**evaluate(m,rows),intents=intents,intent_correct=sum(r['actual']==r['expected'] for r in intents),intent_total=len(intents),unsupported_false_accept=sum(r['expected']==4 and r['actual']!=4 for r in intents),authority=False,caveat='Finite synthetic vocabulary, held field combinations and paraphrases; hard-negative training and explicit unavailable-rationale response; no causal trace, no open conversation.')),flush=True)
if __name__=='__main__':main()
