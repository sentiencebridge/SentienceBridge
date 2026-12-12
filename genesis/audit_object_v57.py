"""Object-specific chronological evidence selection; frozen neural weights.
Weston et al. bAbI: https://arxiv.org/abs/1502.05698
"""
import json,sys,itertools,re
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_answerability_balance import UNKNOWN

OWN=re.compile(r'([A-Za-z]+) owns a ([a-z]+)\.')
GIVE=re.compile(r'([A-Za-z]+) gives the ([a-z]+) to ([A-Za-z]+)\.')
QUESTION=re.compile(r'Who owns the ([a-z]+) now\?')
def select(sentences,q):
    match=QUESTION.fullmatch(q)
    if not match:return None
    target=match[1];selected=[]
    for s in sentences:
        m=OWN.fullmatch(s) or GIVE.fullmatch(s)
        if not m:return None
        if m[2]==target:selected.append(s)
    return selected
def cases():
    for a,b,c,d in itertools.permutations(['Karo','Tavi','Feno','Nolu']):
      for obj,other in [('ball','book'),('book','ball')]:
        first=f'{a} owns a {obj}.'
        one=f'{a} gives the {obj} to {b}.'
        two=f'{b} gives the {obj} to {c}.'
        distract=[f'{d} owns a {other}.',f'{d} gives the {other} to {c}.']
        for kind,ss,e in [('irrelevant',[first,*distract],a+'.'),('interleaved',[first,distract[0],one,distract[1],two],c+'.'),('last_distractor',[first,one,*distract],b+'.')]:
            yield dict(kind=kind,sentences=ss,q=f'Who owns the {obj} now?',expected=e)
def main(root,unused,out):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,tok=load(next(root.rglob('diverse.pt')),next(root.rglob('tokenizer.json')))
    def gen(ss,q):
        p=format_request(' '.join(ss),q);cap=min(24,m.config.context-len(tok.encode(p).ids))
        return generate(m,tok,p,max_tokens=cap)['answer'] if cap>0 else UNKNOWN
    assert select(['Karo owns a ball.','Tavi owns a book.'],'Who owns the ball now?')==['Karo owns a ball.']
    assert select(['Karo may have a ball.'],'Who owns the ball now?') is None
    records=[]
    for r in cases():
        s=select(r['sentences'],r['q']);assert s
        records.append(dict(r,selected=s,raw=gen(r['sentences'],r['q']),filtered=gen(s,r['q'])))
    norm=lambda s:s.strip().casefold()
    report={}
    for k in sorted({r['kind'] for r in records}):
      for obj in ('ball','book'):
        rs=[r for r in records if r['kind']==k and r['q']==f'Who owns the {obj} now?']
        report[k+'_'+obj]=dict(total=len(rs),raw=sum(norm(r['raw'])==norm(r['expected']) for r in rs),filtered=sum(norm(r['filtered'])==norm(r['expected']) for r in rs))
    print(json.dumps(dict(protocol='genesis-object-v57',by_kind=report,caveat='Explicit grammar-based object filter, not learned object semantics. Synthetic familiar names and verbs; no checkpoint change or broad claim. Unknown syntax fails closed in filter.')),flush=True)
    (out/'records.json').write_text(json.dumps(records))
if __name__=='__main__':main(*sys.argv[1:])
