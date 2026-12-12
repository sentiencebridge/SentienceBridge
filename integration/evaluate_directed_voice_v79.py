"""Archived cognitive packets; learned question routing and semantic validation."""
import json,sys
from pathlib import Path
import torch
from train_directed_voice_v93 import train,predict,generate,target,HELD,STATUS,NAMES
from cognitive_prompt_v3 import STATUS as STATUS_MAP,NAMES as NAME_MAP
def main(root):
    torch.set_num_threads(2);rows=json.loads(next(Path(root).rglob('handoff.json')).read_text())
    held=list({r['root']:r for r in rows if r['split']=='test32' and r['intent']=='assessment'}.values())
    assert held and not {r['root'] for r in held}&{r['root'] for r in rows if r['split']=='train32'}
    inputs=[]
    for r in held:
        c=r['context'];s=STATUS.index(STATUS_MAP[c['assessment']]);mask=sum(1<<i for i,name in enumerate(NAMES) if name in {NAME_MAP[x] for x in c['unresolvedIds']});nxt=NAMES.index(NAME_MAP[c['nextResearch']['reportId']]) if c['nextResearch'] else 5
        inputs.append((s,mask,nxt))
    for seed in (9301,9302):
        m,clf=train(seed)
        requests=[(r,i,q) for r in inputs for i,g in enumerate(HELD) for q in g]
        predicted=[predict(clf,q) for r,i,q in requests]
        accepted_rows=[(*r,p) for (r,i,q),p in zip(requests,predicted) if p!=4]
        outputs=iter(generate(m,accepted_rows));correct=wrong=withheld=unsupported_accepted=faithfulness_rejected=0;samples=[]
        for (r,i,q),p in zip(requests,predicted):
            if p==4:
                if i==4:correct+=1
                else:withheld+=1
                continue
            got=next(outputs)
            # Strict packet-field check (reference validation, not a neural truth detector).
            if got!=target(*r,p):faithfulness_rejected+=1;withheld+=1;continue
            ok=p==i;correct+=ok;wrong+=not ok;unsupported_accepted+=i==4
            if len(samples)<8:samples.append(dict(question=q,expected_intent=i,predicted_intent=p,actual=got))
        assert correct+wrong+withheld==len(requests)
        print(json.dumps(dict(protocol='integration-voice-v79',seed=seed,roots=len(inputs),total=len(requests),correct=correct,wrong=wrong,withheld=withheld,unsupported_accepted=unsupported_accepted,faithfulness_rejected=faithfulness_rejected,samples=samples,authority=False,caveat='Archived synthetic packets, fresh finite paraphrase set including why queries; no recorded causal rationale, strict canonical output validation cannot detect wrong intent or establish truth. No live service or external model.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
