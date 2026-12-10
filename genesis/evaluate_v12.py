"""Compare Genesis v9/v10/v11 checkpoints on identical dialogue probes.
Read-only evaluation; never modifies checkpoints or trains weights.
"""
import argparse, collections, json, hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config, Genesis
from evaluate_dialogue_greedy import answer
from prepare_dialogue_v11 import curriculum

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', action='append', nargs=3, metavar=('LABEL','CHECKPOINT','TOKENIZER'), required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    _,fresh,regression,compositional=curriculum()
    suites={'fresh':fresh,'regression':regression,'compositional':compositional}
    reports={}
    for label,checkpoint,tokenizer in a.model:
        assert label not in reports
        tok=Tokenizer.from_file(tokenizer)
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model=Genesis(Config(**ck['config']))
        model.load_state_dict(ck['model']);model.eval()
        report={'parameters':sum(p.numel() for p in model.parameters()),'config':ck['config'],'tokenizer_sha256':hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest(),'suites':{}}
        for name,rows in suites.items():
            counts=collections.defaultdict(lambda:[0,0])
            results=[]
            for row in rows:
                assert len(tok.encode(row['prompt']).ids)<model.config.context
                actual=answer(model,tok,row['prompt'])
                exact=actual.casefold()==row['expected'].casefold()
                counts[row['category']][0]+=int(exact)
                counts[row['category']][1]+=1
                results.append(dict(row,actual=actual,exact=exact))
            report['suites'][name]=dict(correct=sum(r['exact'] for r in results),total=len(results),categories=dict(counts),results=results)
        reports[label]=report
        print(json.dumps({'model':label,'parameters':report['parameters'],'suites':{k:{x:v for x,v in s.items() if x!='results'} for k,s in report['suites'].items()}}),flush=True)
    assert len({r['tokenizer_sha256'] for r in reports.values()})==1, 'Tokenizer mismatch: comparison requires review'
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
