"""Frozen neural research proposals. No identity oracle or symbolic choice."""
import json,sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from cognitive_prompt_v3 import project

def main(root,out):
    torch.set_num_threads(2)
    root,out=map(Path,(root,out))
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('evidence_best.pt')),map_location='cpu',weights_only=True)
    assert ck['projection']=='evidence'
    m=SpanGateGenesis(Config(**ck['config']))
    m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id']
    m.load_state_dict(ck['model']);m.eval()
    records=[]
    with torch.no_grad():
        for r in json.loads((out/'prompts.json').read_text()):
            assert set(r['context'])=={'claim','evidence'}
            p=project(r,'evidence',0)
            assert len(tok.encode(p).ids)+32<=m.config.context
            actual=answer(m,tok,p,max_tokens=32)
            records.append(dict(id=r['id'],actual=actual))
    (out/'neural.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(dict(phase='neural-proposals',total=len(records),samples=records[:5])),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
