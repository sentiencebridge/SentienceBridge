"""Teacher-forced value alignment diagnostics on fresh transfer prompts."""
import json,sys,unittest,math
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from audit_value_transfer import make_rows
from train_value_alignment import aligned_start
from evaluate_dialogue_greedy import answer

def span_tokens(offsets,start,end):
    return [i for i,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
def token_regions(offsets,start,end):
    value=span_tokens(offsets,start,end)
    assert value
    return dict(prefix=list(range(value[0])),value=value,suffix=list(range(value[-1]+1,len(offsets))))
class Tests(unittest.TestCase):
    def test_regions(self):
        self.assertEqual(token_regions([(0,4),(4,8),(8,10),(10,11)],5,9),dict(prefix=[0],value=[1,2],suffix=[3]))
    def test_special(self):
        self.assertEqual(span_tokens([(0,0),(0,3),(3,5)],1,4),[1,2])
@torch.no_grad()
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    # Use exactly the base and relevant-change cases from the new transfer
    # audit, not a separate claimed independent replication.
    rs=[r for r in make_rows() if r['kind'] in ('base','relevant_change')]
    for tag in ('control','value_alignment'):
        ck=torch.load(next(root.rglob(tag+'_alignment.pt')),map_location='cpu',weights_only=True)
        m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
        rows=[]
        for r in rs:
            pe=tok.encode(r['prompt']);text=' '+r['expected']+'\n<end>';ae=tok.encode(text)
            a=text.index(r['value']);b=a+len(r['value']);regions=token_regions(ae.offsets,a,b)
            ids=pe.ids+ae.ids
            assert len(ids)-1<=m.config.context
            logp,_=m(torch.tensor([ids[:-1]]));pred=logp[0,len(pe.ids)-1:]
            assert len(pred)==len(ae.ids)
            target=torch.tensor(ae.ids)
            nll=-pred.gather(1,target[:,None]).squeeze(1)
            top=pred.argmax(-1).eq(target)
            first=regions['value'][0]
            pair=aligned_start(r,pe,ae)
            pointer=None
            if pair is not None:
                row,positions=pair
                pointer=float(m.pointer_attention[0,row,positions].sum())
            metrics={name:dict(n=len(ix),nll=float(nll[ix].sum()),correct=int(top[ix].sum())) for name,ix in regions.items()}
            actual=answer(m,tok,r['prompt'],max_tokens=24)
            rows.append(dict(r,actual=actual,exact=actual.casefold()==r['expected'].casefold(),first_value_top1=bool(top[first]),first_value_nll=float(nll[first]),start_pointer_mass=pointer,regions=metrics))
        def mean(xs):return sum(xs)/len(xs)
        aligned=[r for r in rows if r['start_pointer_mass'] is not None]
        summary=dict(total=len(rows),exact=sum(r['exact'] for r in rows),first_value_top1=sum(r['first_value_top1'] for r in rows),first_value_nll=mean([r['first_value_nll'] for r in rows]),aligned=len(aligned),mean_start_pointer=mean([r['start_pointer_mass'] for r in aligned]) if aligned else None,regions={name:dict(tokens=sum(r['regions'][name]['n'] for r in rows),mean_nll=sum(r['regions'][name]['nll'] for r in rows)/max(1,sum(r['regions'][name]['n'] for r in rows)),top1=sum(r['regions'][name]['correct'] for r in rows)) for name in ('prefix','value','suffix')},failed_with_correct_first=sum(not r['exact'] and r['first_value_top1'] for r in rows))
        print(json.dumps(dict(arm=tag,summary=summary,examples=[r for r in rows if not r['exact']][:3])),flush=True)
        (out/(tag+'.json')).write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
    print(json.dumps(dict(protocol='genesis-alignment-diagnostic-v1',caveat='Frozen value-alignment models; teacher forcing uses correct prefixes only for diagnosis, not free generation. Same base and relevant-change cases as transfer audit. Pointer masses conditional on aligned tokenization; no causal attribution or independent replication.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
