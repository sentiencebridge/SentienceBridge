"""V20 semantic audit across V19 baseline and both trained arms.
No training on held-out probes. Compare literal and normalized final answers.
"""
import collections,json,re,sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config,Genesis
from evaluate_dialogue_greedy import answer
from prepare_semantic_v20 import probes

def normalize(s):
    return re.sub(r'[^a-z0-9 ]','',s.casefold()).strip()

def main(base,trained,out):
    base,trained,out=map(Path,(base,trained,out))
    out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(trained.rglob('tokenizer.json'))))
    oldtok=Tokenizer.from_file(str(next(base.rglob('tokenizer.json'))))
    assert tok.to_str()==oldtok.to_str()
    rows=probes()
    assert len(rows)==288
    assert len(set(r['prompt'] for r in rows))==len(rows)
    comparisons={}
    for tag,path in [('v18',next(base.rglob('checkpoint.pt'))),('v19_language',next(trained.rglob('language_control.pt'))),('v19_integrated',next(trained.rglob('integrated.pt')))]:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        m=Genesis(Config(**ck['config']));m.load_state_dict(ck['model']);m.eval()
        results=[];counts=collections.defaultdict(lambda:dict(exact=0,normalized=0,total=0))
        for r in rows:
            assert len(tok.encode(r['prompt']).ids)<m.config.context
            got=answer(m,tok,r['prompt'],max_tokens=32)
            exact=got.casefold()==r['expected'].casefold()
            norm=normalize(got)==normalize(r['expected'])
            results.append(dict(r,actual=got,exact=exact,normalized=norm))
            c=counts[r['category']];c['exact']+=int(exact);c['normalized']+=int(norm);c['total']+=1
        report=dict(model=tag,exact=sum(r['exact'] for r in results),normalized=sum(r['normalized'] for r in results),total=len(results),categories=dict(counts),results=results)
        (out/(tag+'.json')).write_text(json.dumps(report,indent=2))
        comparisons[tag]={k:v for k,v in report.items() if k!='results'}
        print(json.dumps(comparisons[tag]),flush=True)
        for category in sorted(counts):
            for correct in [True,False]:
                examples=[r for r in results if r['category']==category and r['normalized']==correct][:3]
                for r in examples:print(json.dumps(dict(model=tag,**r)),flush=True)
    (out/'comparison.json').write_text(json.dumps(comparisons,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
