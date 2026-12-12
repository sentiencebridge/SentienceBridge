"""Test evidence reconciliation on new synthetic paraphrases, complements and conflicts.
Inspired by SNLI: https://nlp.stanford.edu/projects/snli/ . No weight changes.
"""
import json,sys,itertools
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_answerability_probe_v49 import features
from train_answerability_balance import UNKNOWN
def norm(s):return ' '.join(s.casefold().split())
def main(modelroot,headroot,out):
    modelroot,headroot,out=map(Path,(modelroot,headroot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,tok=load(next(modelroot.rglob('diverse.pt')),next(modelroot.rglob('tokenizer.json')));m.eval()
    ck=torch.load(next(headroot.rglob('evidence_head.pt')),map_location='cpu',weights_only=True)
    head=torch.nn.Linear(len(ck['mean']),1);head.load_state_dict(ck['head']);head.eval()
    pools=[
     (['Rami Velo','Keni Dova','Mori Penu'],'My name is {}.','I go by the name {}.','A guest is named {}.','What is my name?','Your name is {}.','I enjoy painting.'),
     (['reading old maps','carving tiny birds','sewing blue bags'],'I enjoy {}.','My pastime is {}.','A guest enjoys {}.','What do I enjoy doing?','You enjoy {}.','My name is Tavi.'),
     (['baked pear slices','fresh carrot salad','warm corn soup'],'My favorite food is {}.','The meal I favor is {}.','A guest likes {}.','What is my favorite food?','Your favorite food is {}.','My hobby is singing.')]
    def gen(s,q):return generate(m,tok,format_request(s,q))['answer']
    def support(s,q):
      with torch.no_grad():return float(head((features(m,tok,format_request(s,q))-ck['mean'])/ck['std']))>=0
    records=[]
    for vs,f,g,h,q,ans,complement in pools:
      for a,b in itertools.permutations(vs,2):
        for kind,ss,expected in [('three_agree',[f.format(a),complement,g.format(a)],ans.format(a)),('late_conflict',[f.format(a),complement,g.format(b)],UNKNOWN),('early_conflict',[g.format(b),f.format(a),complement],UNKNOWN),('distractor_only',[h.format(a),complement,h.format(b)],UNKNOWN)]:
          supports=list(dict.fromkeys(s for s in ss if support(s,q)))
          vals=[gen(s,q) for s in supports]
          raw=gen(' '.join(ss),q)
          v52=vals[0] if len(vals)==1 else UNKNOWN
          # Agreement across separately generated candidates; not a semantic verifier.
          reconciled=vals[0] if vals and all(norm(v)==norm(vals[0]) and norm(v)!=norm(UNKNOWN) for v in vals) else UNKNOWN
          # Retain unknowns as uncertainty; use a candidate only if the raw
          # context and every non-abstaining selected sentence agree.
          nonunknown=[v for v in vals if norm(v)!=norm(UNKNOWN)]
          candidate=nonunknown[0] if nonunknown and all(norm(v)==norm(nonunknown[0]) for v in nonunknown) and norm(raw)==norm(nonunknown[0]) else UNKNOWN
          # Require a supported candidate to survive reversing context order.
          reverse=gen(' '.join(reversed(ss)),q)
          stable=candidate if norm(candidate)==norm(reverse) else UNKNOWN
          records.append(dict(stable=stable,candidate=candidate,kind=kind,expected=expected,raw=raw,v52=v52,reconciled=reconciled,candidates=vals))
    report={}
    for k in ['three_agree','late_conflict','early_conflict','distractor_only']:
      rs=[r for r in records if r['kind']==k]
      report[k]=dict(total=len(rs),**{a:sum(norm(r[a])==norm(r['expected']) for r in rs) for a in ['raw','v52','reconciled','candidate','stable']},wrong_stable=sum(norm(r['stable'])!=norm(UNKNOWN) and norm(r['stable'])!=norm(r['expected']) for r in rs),wrong_candidate=sum(norm(r['candidate'])!=norm(UNKNOWN) and norm(r['candidate'])!=norm(r['expected']) for r in rs),wrong_reconciled=sum(norm(r['reconciled'])!=norm(UNKNOWN) and norm(r['reconciled'])!=norm(r['expected']) for r in rs))
    print(json.dumps(dict(protocol='genesis-reconcile-v55',by_kind=report,caveat='Three-sentence combinations and order contrasts using previously examined vocabulary; frozen weights and support head. Order stability is not semantic proof. Agreement may repeat a shared error; no general natural language inference claim.')),flush=True)
    (out/'records.json').write_text(json.dumps(records))
if __name__=='__main__':main(*sys.argv[1:])
