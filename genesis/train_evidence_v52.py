"""Frozen sentence-level evidence supervision, inspired by HotpotQA and FEVER.
No modification of Genesis weights. Synthetic two-sentence context only.
https://aclanthology.org/D18-1259/ https://aclanthology.org/N18-1074/
"""
import json,sys,random,itertools
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_answerability_probe_v49 import features
from train_answerability_balance import UNKNOWN
from train_contextual_query import NAMES,TRAIN_H,TRAIN_F
TRAIN=[
("My name is {}.","A colleague is named {}.","What name do I use?","Your name is {}."),
("I enjoy {}.","A colleague enjoys {}.","What hobby do I enjoy?","You enjoy {}."),
("My favorite food is {}.","A colleague likes {}.","What food do I like best?","Your favorite food is {}.")]
TEST=[
(["Ravu Meli","Teno Basi","Felu Daro"],"The name I go by is {}.","My guest goes by {}.","What name do I go by?","Your name is {}."),
(["repairing old clocks","making paper cranes","drawing green trees"],"My preferred pastime is {}.","My guest's pastime is {}.","Which pastime do I prefer?","You enjoy {}."),
(["baked purple yams","fresh melon salad","warm rice pudding"],"I prefer the meal {}.","My guest prefers the meal {}.","What is my preferred meal?","Your favorite food is {}.")]
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(521)
    m,tok=load(next(root.rglob('diverse.pt')),next(root.rglob('tokenizer.json')));m.eval()
    rng=random.Random(521);train={}
    for i,(own,other,q,ans) in enumerate(TRAIN):
      for v in rng.sample(list(dict.fromkeys([NAMES,TRAIN_H,TRAIN_F][i])),min(30,len(set([NAMES,TRAIN_H,TRAIN_F][i])))):
        train[format_request(own.format(v),q)]=1
        train[format_request(other.format(v),q)]=0
    X=torch.stack([features(m,tok,p) for p in train]);y=torch.tensor(list(train.values()),dtype=torch.float)
    mu=X.mean(0);sd=X.std(0).clamp_min(.01);X=(X-mu)/sd
    head=torch.nn.Linear(X.shape[1],1);opt=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.02)
    for _ in range(120):
      opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(head(X).squeeze(-1),y);loss.backward();opt.step()
    def support(s,q):
      p=format_request(s,q);assert p not in train
      with torch.no_grad():return float(head((features(m,tok,p)-mu)/sd).sigmoid())>=.5
    records=[]
    for vs,own,other,q,ans in TEST:
      for a,b in itertools.permutations(vs,2):
        for kind,ss,labels,ex in [('supported',[own.format(a),other.format(b)],[1,0],ans.format(a)),('missing',[other.format(a),other.format(b)],[0,0],UNKNOWN),('conflict',[own.format(a),own.format(b)],[1,1],UNKNOWN),('duplicate',[own.format(a),own.format(a)],[1,1],ans.format(a))]:
          flags=[support(s,q) for s in ss]
          unique=list(dict.fromkeys(s for s,f in zip(ss,flags) if f))
          raw=generate(m,tok,format_request(' '.join(ss),q))['answer']
          gated=generate(m,tok,format_request(unique[0],q))['answer'] if len(unique)==1 else UNKNOWN
          records.append(dict(kind=kind,raw=raw,gated=gated,expected=ex,flags=flags,labels=labels))
    report={}
    for kind in ['supported','missing','conflict','duplicate']:
      rs=[r for r in records if r['kind']==kind];report[kind]=dict(total=len(rs),raw=sum(r['raw'].casefold()==r['expected'].casefold() for r in rs),gated=sum(r['gated'].casefold()==r['expected'].casefold() for r in rs),support_correct=sum(a==b for r in rs for a,b in zip(r['flags'],r['labels'])))
    torch.save(dict(head=head.state_dict(),mean=mu,std=sd),out/'evidence_head.pt')
    print(json.dumps(dict(protocol='genesis-evidence-v52',train_prompts=len(train),by_kind=report,caveat='Sentence boundaries supplied by synthetic fixture; distinct predicted supporting sentences are conservatively treated as ambiguous; paraphrased duplicate and multi-hop evidence not handled. Frozen generator; no promotion.')),flush=True)
    (out/'records.json').write_text(json.dumps(records))
if __name__=='__main__':main(*sys.argv[1:])
