"""V38 copy supervision at actual answer-token positions.

Only training and teacher-forced diagnostics use annotated answer spans.
Autoregressive inference is the unchanged RoleQuestionGenesis model.
"""
import torch
import json
from dialogue_v37 import rows_for_scene,span_indices,scene
from evaluate_dialogue_greedy import answer

def aligned_targets(row,tok,formatter):
    enc,pos,_,value=span_indices(row,tok,formatter)
    suffix=' '+row['expected']+'\n<end>'
    a=tok.encode(suffix)
    start=suffix.rfind(row['ground_value'])
    assert start>=0
    end=start+len(row['ground_value'])
    targets=[]
    unmatched=0
    for j,(lo,hi) in enumerate(a.offsets):
        if lo>=end or hi<=start:continue
        source=[i for i in value if enc.ids[i]==a.ids[j]]
        if source:targets.append((pos+j,source,a.ids[j]))
        else:unmatched+=1
    return targets,unmatched

def copy_terms(model,gate,row,tok,formatter,batch_index,targets):
    aligned,unmatched=aligned_targets(row,tok,formatter)
    terms=[]
    for pos,source,token in aligned:
        assert int(targets[batch_index,pos])==token
        mass=model.pointer_attention[batch_index,pos,source].sum()
        # Joint probability of choosing the copy channel and the source token.
        terms.append(-torch.log(mass.clamp_min(1e-12))-torch.nn.functional.logsigmoid(gate[batch_index,pos,0]))
    return terms,len(aligned),unmatched

def new_episodes(names,split,seed,n):
    import random
    rng=random.Random(seed)
    # New test-only surface forms and values; training remains V37 scenes.
    replacements={
      'The name people use for me is ':'People address me by the name ',
      'For recreation I usually choose ':'In my spare hours I prefer ',
      'Of all meals I most enjoy ':'The dish I favor above all others is ',
      'What is the name I use for myself?':'Which name belongs to me?',
      'What is the name you use for yourself?':'Which name belongs to you?',
      'Which recreational activity did I mention?':'What activity fills my leisure time?',
      'Which meal did I say I most enjoy?':'What dish did I tell you I favor?',
      'The place I call home is ':'My own hometown is ',
      'The place my friend calls home is ':'The hometown of my friend is ',
      'Which place did I say was my own home?':'Which town is my personal home?',
      'Which place did I say was my friend’s home?':'Which town is home to my friend?',
      'The name of someone I call a friend is ':'A friend of mine has the name ',
      'The previous name was wrong; my friend uses ':'I need to fix the earlier name; my friend is called ',
      'What name did I say my friend uses?':'What name belongs to my friend?',
      'rowing':'canoeing','surfing':'skiing','climbing':'bowling',
      'mushrooms':'lentils','oranges':'waffles','pancakes':'grapes'}
    eps=[]
    for i in range(n):
        ep=scene(rng,names,split,i%5)
        def transform(s):
            if s is None:return None
            for a,b in replacements.items():s=s.replace(a,b)
            return s
        eps.append(dict(kind=ep['kind'],turns=[tuple(transform(x) for x in t) for t in ep['turns']]))
    return eps

@torch.no_grad()
def evaluate_copy(model,tok,formatter,eps,tag,step,out,phase,gate_capture):
    model.eval()
    records=[]
    for i,ep in enumerate(eps):
        for r in rows_for_scene(ep,model,tok,formatter,max_tokens=20):
            if 'ground_fact' not in r:continue
            prompt=formatter(r['prompt'])
            actual=answer(model,tok,prompt,max_tokens=20)
            enc=tok.encode(prompt).ids
            a=tok.encode(' '+r['expected']+'\n<end>').ids
            ids=enc+a
            assert len(ids)<=model.config.context+1
            logp,_=model(torch.tensor([ids[:-1]]))
            gate=gate_capture['value']
            aligned,unmatched=aligned_targets(r,tok,formatter)
            vals=[dict(position=p,source_mass=float(model.pointer_attention[0,p,source].sum()),
                copy_gate=float(gate[0,p,0].sigmoid()),target_probability=float(logp[0,p,t].exp()),
                token_correct=int(logp[0,p].argmax())==t) for p,source,t in aligned]
            records.append(dict(episode=i,kind=ep['kind'],prompt=r['prompt'],expected=r['expected'],actual=actual,
                exact=actual.casefold()==r['expected'].casefold(),value_present=r['ground_value'].casefold() in actual.casefold(),
                aligned=len(vals),unmatched=unmatched,tokens=vals))
    tokens=[t for r in records for t in r['tokens']]
    report=dict(model=tag,step=step,phase=phase,copy_diagnostics=dict(rows=len(records),
      exact=sum(r['exact'] for r in records),value_present=sum(r['value_present'] for r in records),
      aligned_tokens=len(tokens),unmatched_tokens=sum(r['unmatched'] for r in records),
      mean_source_mass=sum(t['source_mass'] for t in tokens)/max(1,len(tokens)),
      mean_copy_gate=sum(t['copy_gate'] for t in tokens)/max(1,len(tokens)),
      mean_target_probability=sum(t['target_probability'] for t in tokens)/max(1,len(tokens)),
      teacher_forced_token_correct=sum(t['token_correct'] for t in tokens)))
    if phase=='test':report['samples']=records[:10]
    (out/f'{tag}_copy_{phase}_{step}.json').write_text(json.dumps(dict(report,records=records),indent=2))
    print(json.dumps(report),flush=True)
    return report['copy_diagnostics']
