"""Training-only ordered span supervision and V40 held-out dialogue.
The model's forward pass never receives these span annotations.
"""
import random
import torch
from torch.nn import functional as F
from dialogue_v37 import span_indices
from dialogue_v39 import scene as base_scene,ACTS,FOODS

def scene(rng,names,split,kind=None):
    ep=base_scene(rng,names,split,kind)
    values=list(dict.fromkeys(t[3] for t in ep['turns'] if t[3] is not None))
    changes={}
    for value in values:
        if value in ACTS[split]:
            if split=='test':
                changes[value]=rng.choice(['restoring old radios','making paper lanterns','hiking mountain trails','playing acoustic guitar'])
            elif split=='val':
                changes[value]=rng.choice(['writing short poems','carving wooden bowls'])
            elif rng.random()<.5:changes[value]=value+' outdoors'
        elif value in FOODS[split]:
            if split=='test':
                changes[value]=rng.choice(['warm apple pie','roasted red potatoes','fresh tomato salad','spiced lentil soup'])
            elif split=='val':
                changes[value]=rng.choice(['grilled sweet peppers','steamed green beans'])
            elif rng.random()<.5:changes[value]=value+' with herbs'
        elif rng.random()<.5:
            changes[value]=value+' '+rng.choice([n for n in names if n not in value.split()])
    def transform(s):
        if s is None:return None
        for old,new in changes.items():s=s.replace(old,new)
        return s
    return dict(kind=ep['kind'],turns=[tuple(transform(x) for x in t) for t in ep['turns']])

def episodes(names,split,seed,n):
    rng=random.Random(seed)
    return [scene(rng,names,split,i%5) for i in range(n)]

def ordered_span(row,tok,formatter):
    enc,pos,_,source=span_indices(row,tok,formatter)
    suffix=' '+row['expected']+'\n<end>'
    a=tok.encode(suffix)
    start=suffix.rfind(row['ground_value']);assert start>=0
    end=start+len(row['ground_value'])
    answer=[j for j,(lo,hi) in enumerate(a.offsets) if lo<end and hi>start]
    if not answer or [enc.ids[i] for i in source]!=[a.ids[j] for j in answer]:return []
    if any(b!=a+1 for a,b in zip(source,source[1:])) or any(b!=a+1 for a,b in zip(answer,answer[1:])):return []
    return [(pos+j,i,a.ids[j]) for j,i in zip(answer,source)]

def continuation_terms(m,row,tok,formatter,index,targets):
    span=ordered_span(row,tok,formatter)
    if not span:return [],0
    terms=[]
    # Do not advance a source span before its first token; stop when it ends.
    first=span[0][0];last=span[-1][0]
    for p in (first,last+1):
        if p<targets.shape[1] and int(targets[index,p])!=-100:
            terms.append(F.softplus(m.continuation_logit[index,p,0]))
    for p,i,token in span[1:]:
        assert int(targets[index,p])==token
        mass=m.continuation_attention[index,p,i]
        terms.append(-torch.log(mass.clamp_min(1e-12))+F.softplus(-m.continuation_logit[index,p,0]))
    return terms,max(0,len(span)-1)

@torch.no_grad()
def continuation_diagnostic(m,tok,formatter,eps,tag,step,out,phase):
    import json
    from dialogue_v37 import rows_for_scene
    from evaluate_dialogue_greedy import answer
    m.eval();records=[]
    for i,ep in enumerate(eps):
        for row in rows_for_scene(ep,m,tok,formatter,max_tokens=24):
            if 'ground_fact' not in row:continue
            p=formatter(row['prompt'])
            a=tok.encode(' '+row['expected']+'\n<end>').ids
            ids=tok.encode(p).ids+a
            logp,_=m(torch.tensor([ids[:-1]]))
            aligned=ordered_span(row,tok,formatter)
            values=[]
            for pos,src,token in aligned[1:]:
                values.append(dict(source_mass=float(m.pointer_attention[0,pos,src]),
                  continuation_mass=float(m.continuation_attention[0,pos,src]) if hasattr(m,'continuation_attention') else None,
                  continuation_weight=float(m.continuation_weight[0,pos,0]) if hasattr(m,'continuation_weight') else None,
                  target_probability=float(logp[0,pos,token].exp()),correct=int(logp[0,pos].argmax())==token))
            records.append(dict(episode=i,expected=row['expected'],actual=answer(m,tok,p,max_tokens=24),values=values))
    ts=[t for r in records for t in r['values']]
    means={k:sum(t[k] for t in ts if t[k] is not None)/max(1,sum(t[k] is not None for t in ts)) for k in ['source_mass','continuation_mass','continuation_weight','target_probability']}
    result=dict(rows=len(records),ordered_transitions=len(ts),teacher_forced_correct=sum(t['correct'] for t in ts),**means)
    report=dict(model=tag,step=step,phase=phase,continuation=result)
    if phase=='test':report['samples']=records[:8]
    (out/f'{tag}_continuation_{phase}_{step}.json').write_text(json.dumps(dict(report,records=records),indent=2))
    print(json.dumps(report),flush=True);return result
