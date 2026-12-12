"""Score fixed candidate assessment phrases with frozen model, not an answer oracle."""
import json,sys,random,math,copy
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_packet_handoff_v35 import project,short_answer
from cognitive_prompt_v3 import STATUS
def main(root,tokroot,out):
    root,tokroot,out=map(Path,(root,tokroot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ck=torch.load(next(root.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
    rows=json.loads(next(root.rglob('handoff.json')).read_text())
    train=[r for r in rows if r['split']=='train32' and r['intent']=='assessment'];test=[r for r in rows if r['split']=='test32' and r['intent']=='assessment']
    assert not {r['root'] for r in train}&{r['root'] for r in test}
    candidates=['The claim is '+s+'.' for s in STATUS.values()]
    @torch.no_grad()
    def score(p,a):
        ids=tok.encode(p).ids;full=tok.encode(p+' '+a+' <end>').ids
        assert full[:len(ids)]==ids and len(full)<=m.config.context
        lp,_=m(torch.tensor([full[:-1]]))
        vals=lp[0,len(ids)-1:, :].gather(-1,torch.tensor(full[len(ids):]).unsqueeze(-1)).squeeze(-1)
        return float(vals.sum())
    def evalrows(rs,variants):
        records=[]
        for r in rs:
          for v in variants:
            p=project(r,'packet',v);t=short_answer(r);raw=answer(m,tok,p,max_tokens=min(32,m.config.context-len(tok.encode(p).ids)))
            scores=sorted([(score(p,a),a) for a in candidates],reverse=True)
            # Same packet, independent wording; agreement is not proof of accuracy.
            alternate=project(r,'packet',6)
            second=sorted([(score(alternate,a),a) for a in candidates],reverse=True)
            third=sorted([(score(project(r,'packet',9),a),a) for a in candidates],reverse=True)
            records.append(dict(root=r['root'],expected=t,raw=raw,ranked=scores[0][1],margin=min(scores[0][0]-scores[1][0],second[0][0]-second[1][0],third[0][0]-third[1][0]),agree=scores[0][1]==second[0][1]==third[0][1]))
        return records
    cal=evalrows(train,(7,));held=evalrows(test,(8,10))
    # Counterfactual packet-field interventions, not ground truth changes.
    cf=[]
    for r in test:
        z=copy.deepcopy(r);z['context']['assessment']='provenance-undetermined' if r['context']['assessment']!='provenance-undetermined' else 'provisionally-supported';cf.append(z)
    changed=evalrows(cf,(8,10))
    def report(rs,threshold):
        accept=[r for r in rs if r['agree'] and r['margin']>=threshold]
        return dict(total=len(rs),greedy=sum(r['raw'].casefold()==r['expected'].casefold() for r in rs),ranked=sum(r['ranked']==r['expected'] for r in rs),accepted=len(accept),correct=sum(r['ranked']==r['expected'] for r in accept))
    # Fixed threshold chosen before this run; count independent root groups,
    # not correlated paraphrases as independent trials.
    threshold=2.0
    def grouped(rs):
        groups={}
        for r in rs:groups.setdefault(r['root'],[]).append(r)
        accepted=[g for g in groups.values() if any(r['agree'] and r['margin']>=threshold for r in g)]
        errors=sum(any(r['agree'] and r['margin']>=threshold and r['ranked']!=r['expected'] for r in g) for g in accepted)
        n=len(accepted)
        # Exact one-sided binomial upper bound (illustrative IID assumption).
        lo,hi=0.,1.
        if n and errors<n:
            for _ in range(60):
                p=(lo+hi)/2
                cdf=sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(errors+1))
                if cdf>.05:lo=p
                else:hi=p
        return dict(roots=len(groups),accepted_roots=n,error_roots=errors,upper95=hi)
    cert=grouped(cal);test_stats=grouped(held)
    qualified=False # previously inspected roots and training-root calibration cannot authorize deployment
    print(json.dumps(dict(protocol='integration-counterfactual-v58',fixed_threshold=threshold,calibration=report(cal,threshold),calibration_roots=cert,diagnostic=report(held,threshold),diagnostic_roots=test_stats,counterfactual=report(changed,threshold),changed_pairs=sum(a['ranked']!=b['ranked'] for a,b in zip(held,changed)),pairs=len(held),qualified=qualified,operational_accepted=report(held,threshold)['accepted'] if qualified else 0,caveat='Three-form agreement; counterfactual changes explicit assessment field only, tests faithfulness to packet, not independent reasoning or valid changed evidence; fixed margin 2; exhaustive historical assessment rows; deployment qualification disabled regardless of score. Root-grouped illustrative exact binomial bound assuming independent representative roots; historical synthetic roots and prior threshold exploration violate strong deployment certification assumptions. No production authority or reciprocal learning.'),allow_nan=False),flush=True)
    (out/'records.json').write_text(json.dumps(dict(calibration=cal,held=held)))
if __name__=='__main__':main(*sys.argv[1:])
