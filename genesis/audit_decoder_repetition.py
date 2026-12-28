"""Frozen decoder ablation after repetitive copying was observed."""
import json,sys,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from audit_counterfactual_evidence import make_rows
from audit_position_transfer import reasoning

def blocked_tokens(generated,n=3):
    if len(generated)<n-1:return set()
    prefix=generated[-(n-1):]
    return {generated[i+n-1] for i in range(len(generated)-n+1) if generated[i:i+n-1]==prefix}
def repeated(generated,n=3):
    spans=[tuple(generated[i:i+n]) for i in range(len(generated)-n+1)]
    return len(spans)-len(set(spans))
@torch.no_grad()
def decode(m,tok,prompt,block=False,max_tokens=24):
    ids=tok.encode(prompt).ids;generated=[]
    for _ in range(max_tokens):
        x=torch.tensor([ids[-m.config.context:]],dtype=torch.long)
        logits,_=m(x);scores=logits[0,-1].clone()
        if block:
            bans=blocked_tokens(generated)
            if bans:scores[list(bans)]=-torch.inf
        nxt=int(scores.argmax());ids.append(nxt);generated.append(nxt)
        text=tok.decode(generated)
        if '<end>' in text or '\nHuman:' in text or '\nGenesis:' in text:break
    actual=tok.decode(generated).split('<end>',1)[0].split('\nHuman:',1)[0].split('\nGenesis:',1)[0].strip()
    return actual,repeated(generated)
class Tests(unittest.TestCase):
    def test_block(self):
        self.assertEqual(blocked_tokens([1,2,3,1,2]),{3})
        self.assertEqual(blocked_tokens([1,2,3,4]),set())
        self.assertEqual(repeated([1,2,3,1,2,3]),1)
        self.assertEqual(blocked_tokens([1]),set())
@torch.no_grad()
def main(root,out):
    torch.set_num_threads(2);root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    audit=[r for r in make_rows() if r['kind'] in ('base','relevant_change')]
    novel=[]
    for r in audit[::2]:
        p=r['prompt'].replace('I am usually introduced under the name ','People normally know me as ').replace('One way I spend my leisure time is ','For relaxation my chosen activity is ').replace('The thing I most like to eat is ','When I can choose a meal I prefer ').replace('Which name belongs to me?','What is the name I use?').replace('How do I spend my time when free?','What is my leisure activity?').replace('Which food would I choose over others?','What meal would I pick?')
        assert p!=r['prompt']
        novel.append(dict(r,prompt=p))
    suites={'prior_audit':audit,'new_wording':novel,'reasoning':list(reasoning())}
    for tag in ('control','evidence'):
        ck=torch.load(next(root.rglob(tag+'_evidence.pt')),map_location='cpu',weights_only=True)
        m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
        # Hook affects only continuation mixture, preserving copy and vocab paths.
        initial,_=decode(m,tok,audit[0]['prompt'])
        assert initial==answer(m,tok,audit[0]['prompt'],max_tokens=24)
        rows=[]
        for arm in ('greedy','block_repeat','no_continuation','both'):
            handle=None
            if arm in ('no_continuation','both'):
                handle=m.continuation_gate.register_forward_hook(lambda module,args,output:torch.full_like(output,-1000.))
            try:
                for suite,rs in suites.items():
                    result=[]
                    for r in rs:
                        assert len(tok.encode(r['prompt']).ids)+24<=m.config.context
                        actual,repeat=decode(m,tok,r['prompt'],arm in ('block_repeat','both'))
                        if handle is not None:assert float(m.continuation_weight.max())<1e-6
                        row=dict(r,actual=actual,correct=actual.casefold()==r['expected'].casefold(),repeat=repeat,arm=arm,suite=suite)
                        result.append(row);rows.append(row)
                    print(json.dumps(dict(checkpoint=tag,arm=arm,suite=suite,total=len(result),correct=sum(r['correct'] for r in result),repeated_outputs=sum(r['repeat']>0 for r in result),repeat_ngrams=sum(r['repeat'] for r in result),examples=[r for r in result if not r['correct']][:2])),flush=True)
            finally:
                if handle is not None:handle.remove()
        (out/(tag+'_decoder_audit.json')).write_text(json.dumps(rows,indent=2))
    print(json.dumps(dict(protocol='genesis-decoder-ablation-v1',caveat='Frozen control and evidence-supervised checkpoints. Reuses 144 previously audited paired prompts and 72 new wording variants of the same scenes, plus 60 narrow reasoning prompts. Three-token blocking and continuation-gate disabling are inference-only diagnostic interventions. No training, no general-language claims.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
