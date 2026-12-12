"""Compare actual frozen neural outputs and explicitly labeled packet checks."""
import json,sys,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from cognitive_prompt_v3 import short_answer,project,content_match,overstatement
from packet_checked_response import checked_response
class Tests(unittest.TestCase):
    def test_gate(self):
        r=dict(intent='assessment',context=dict(complete=True,assessment='provenance-undetermined',evidence=[dict(id='mem_base')]))
        self.assertEqual(checked_response(r,'The claim is provisionally supported.')['mode'],'abstain')
        fallback=checked_response(r,'The claim is provisionally supported.',True)
        self.assertEqual(fallback['mode'],'symbolic');self.assertEqual(fallback['answer'],'The claim is uncertain.')
        self.assertEqual(checked_response(r,'The claim is uncertain.')['mode'],'neural')
        r['context']['complete']=False;self.assertIsNone(checked_response(r,'The claim is uncertain.',True)['answer'])
@torch.no_grad()
def main(root,out):
    root,out=map(Path,(root,out));torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('observed_feedback_model.pt')),map_location='cpu',weights_only=True)
    m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
    rows=json.loads((out/'handoff.json').read_text());records=[]
    assert len(rows)==432
    for r in rows:
        r['answer']=short_answer(r)
        # Intent is supplied by the structured request, not inferred from open chat.
        neural={}
        for mode in ('evidence','packet'):
            p=project(r,mode,2)
            cap=min(32,m.config.context-len(tok.encode(p).ids));assert cap>0
            generated=answer(m,tok,p,max_tokens=cap)
            neural[mode]=dict(actual=generated,correct=content_match(r,generated),overstatement=overstatement(r,generated))
        gate=checked_response(r,neural['packet']['actual'])
        hybrid=checked_response(r,neural['packet']['actual'],True)
        records.append(dict(id=r['id'],root=r['root'],stage=r['stage'],intent=r['intent'],expected=r['answer'],neural=neural,gate=gate,hybrid=hybrid))
    def stats(rs):
        return dict(total=len(rs),evidence_correct=sum(r['neural']['evidence']['correct'] for r in rs),packet_correct=sum(r['neural']['packet']['correct'] for r in rs),evidence_overstatement=sum(r['neural']['evidence']['overstatement'] for r in rs),packet_overstatement=sum(r['neural']['packet']['overstatement'] for r in rs),neural_accepted=sum(r['gate']['mode']=='neural' for r in rs),abstained=sum(r['gate']['mode']=='abstain' for r in rs),symbolic_fallback=sum(r['hybrid']['mode']=='symbolic' for r in rs))
    summary=dict(protocol='packet-checked-handoff-v32',overall=stats(records),by_intent={k:stats([r for r in records if r['intent']==k]) for k in ('assessment','uncertainty','evidence','research')},by_stage={k:stats([r for r in records if r['stage']==k]) for k in ('unresolved','partial','resolved')},examples=[r for r in records if r['gate']['mode']=='abstain'][:3],caveat='Fresh synthetic roots from existing generator, no signature overlap with V23 train/test. Actual frozen observed-feedback neural checkpoint. Structured request supplies intent. Packet consistency uses strict exact normalized template checks and optional explicitly labeled symbolic fallback; this is not autonomous semantic verification, external truth, or a claim of neural accuracy for fallback. No production changes.')
    print(json.dumps(summary),flush=True);(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'records.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
