"""Evaluate a new Genesis research verbalizer on actual archived cognitive handoff packets."""
import json,sys
from pathlib import Path
import torch
from train_cognitive_voice_v91 import STATUS,NAMES,train,evaluate,split,target,generate
from cognitive_prompt_v3 import STATUS as STATUS_MAP,NAMES as NAME_MAP
def main(root):
    torch.set_num_threads(2)
    rows=json.loads(next(Path(root).rglob('handoff.json')).read_text())
    held=list({r['root']:r for r in rows if r['split']=='test32' and r['intent']=='assessment'}.values())
    assert held and not {r['root'] for r in held}&{r['root'] for r in rows if r['split']=='train32'}
    inputs=[]
    for r in held:
        c=r['context'];s=STATUS.index(STATUS_MAP[c['assessment']]);mask=sum(1<<i for i,name in enumerate(NAMES) if name in {NAME_MAP[x] for x in c['unresolvedIds']});nxt=NAMES.index(NAME_MAP[c['nextResearch']['reportId']]) if c['nextResearch'] else 5
        inputs.append((s,mask,nxt))
    for seed in (9101,9102):
        m=train(seed)
        for name,part in [('all_held_roots',inputs),('unseen_field_combinations',[r for r in inputs if split(r)]),('seen_field_combinations',[r for r in inputs if not split(r)])]:
            if not part:continue
            print(json.dumps(dict(protocol='integration-voice-v77',seed=seed,condition=name,**evaluate(m,part),authority=False,caveat='Actual archived synthetic cognitive handoff packets, structured fields encoded explicitly, new small Genesis model trained on synthetic field combinations only. No user question parsing, no live service, no independent reasoning or external model.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
