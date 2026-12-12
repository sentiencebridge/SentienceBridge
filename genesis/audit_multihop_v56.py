"""Frozen multi-hop transfer benchmark; no training or checkpoint modification.
Research: https://proceedings.mlr.press/v80/lake18a.html
"""
import json,sys,itertools
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_answerability_probe_v49 import features
from train_answerability_balance import UNKNOWN

def norm(s):return ' '.join(s.casefold().split())
def cases():
    names=['Karo','Tavi','Feno','Nolu']
    for a,b,c,d in itertools.permutations(names):
        first=f'{a} owns a ball.'
        hop1=f'{a} gives the ball to {b}.'
        hop2=f'{b} gives the ball to {c}.'
        distract=f'{d} owns a book.'
        for kind,ss,expected in [
            ('one_transfer',[first,hop1,distract],b+'.'),
            ('two_transfers',[first,hop1,hop2],c+'.'),
            ('irrelevant_transfer',[first,f'{b} gives a book to {c}.',distract],a+'.'),
            ('three_transfers',[first,hop1,hop2,f'{c} gives the ball to {d}.'],d+'.')]:
            yield dict(kind=kind,sentences=ss,expected=expected)
def main(modelroot,headroot,out):
    modelroot,headroot,out=map(Path,(modelroot,headroot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,tok=load(next(modelroot.rglob('diverse.pt')),next(modelroot.rglob('tokenizer.json')));m.eval()
    ck=torch.load(next(headroot.rglob('evidence_head.pt')),map_location='cpu',weights_only=True)
    head=torch.nn.Linear(len(ck['mean']),1);head.load_state_dict(ck['head']);head.eval()
    q='Who owns the ball now?'
    def gen(ss):
        p=format_request(' '.join(ss),q)
        cap=min(24,m.config.context-len(tok.encode(p).ids))
        if cap<1:return UNKNOWN
        return generate(m,tok,p,max_tokens=cap)['answer']
    def support(s):
        with torch.no_grad():return float(head((features(m,tok,format_request(s,q))-ck['mean'])/ck['std']))>=0
    records=[]
    for r in cases():
        ss=r['sentences'];raw=gen(ss);chosen=[s for s in ss if support(s)]
        vals=[gen([s]) for s in chosen]
        nonunknown=[v for v in vals if norm(v)!=norm(UNKNOWN)]
        reconciled=nonunknown[0] if nonunknown and all(norm(v)==norm(nonunknown[0]) for v in nonunknown) and norm(raw)==norm(nonunknown[0]) else UNKNOWN
        # Preserve chronological order: reverse is NOT a semantic invariant for transfers.
        # Compare full context against classifier-filtered context without altering chronology.
        filtered=gen(chosen) if chosen else UNKNOWN
        records.append(dict(r,raw=raw,reconciled=reconciled,filtered=filtered,selected=chosen))
    report={}
    for k in sorted({r['kind'] for r in records}):
        rs=[r for r in records if r['kind']==k]
        report[k]=dict(total=len(rs),**{a:sum(norm(r[a])==norm(r['expected']) for r in rs) for a in ('raw','reconciled','filtered')},withheld=sum(norm(r['reconciled'])==norm(UNKNOWN) for r in rs))
    print(json.dumps(dict(protocol='genesis-multihop-v56',by_kind=report,caveat='Synthetic transfer chains with familiar tokens; three/four-step compositions tested but historical training overlap not excluded. No general semantic or moral competence claim. All weights frozen.')),flush=True)
    (out/'records.json').write_text(json.dumps(records))
if __name__=='__main__':main(*sys.argv[1:])
