"""Cognitive interface neural experiment: compact, bounded prompt projection.
Both arms see the same source passages and claim. Only the packet arm sees
computed assessments, identity states and research choice. No answer forcing.
"""
import json
from pathlib import Path

PHRASES={
 'provisionally-supported':'provisionally supported',
 'provisionally-rejected':'provisionally rejected',
 'insufficient-independent-evidence':'not established by independent evidence',
 'contested':'contested',
 'unassessed':'not yet assessed',
 'provenance-undetermined':'undetermined because source identities are uncertain'
}

def load_rows(root,split):
    path=next(Path(root).rglob(split+'.jsonl'))
    rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    assert rows and all(r['split']==split and r['context']['synthetic'] is True for r in rows)
    assert len({r['id'] for r in rows})==len(rows)
    return rows

def project(row,mode):
    assert mode in ('evidence','packet')
    c=row['context']
    text='Claim: '+c['claim']['subject']+' '+c['claim']['object'].lower()+'.'
    # Reversible compact notation: origin labels omit the common synthetic:
    # namespace, while report IDs and all source passages are unchanged.
    for e in c['evidence']:
        origin=e['declaredOrigin']
        assert origin.startswith('synthetic:')
        text+=' '+e['id']+' ('+origin.removeprefix('synthetic:')+'): '+e['excerpt']
    if mode=='packet':
        text+=' Assessment: '+PHRASES[c['assessment']]+'.'
        text+=' Disputed: '+(', '.join(c['unresolvedIds']) or 'none')+'.'
        text+=' Check: '+(c['nextResearch']['reportId'] if c['nextResearch'] else 'none')+'.'
    return 'Human: '+text+'\nHuman: <query_start>'+row['question']+'<query_end>\nGenesis:'

def content_match(row,actual):
    c=row['context'];a=actual.casefold()
    if row['intent']=='assessment':
        phrase=PHRASES[c['assessment']]
        others=[p for k,p in PHRASES.items() if k!=c['assessment']]
        label=(c['claim']['subject']+' '+c['claim']['object']).casefold()
        return phrase in a and label in a and not any(p in a for p in others)
    if row['intent']=='uncertainty':
        return (all(x.casefold() in a for x in c['unresolvedIds']) and
                PHRASES[c['assessment']] in a and
                ('disputed' in a or 'unresolved' in a)) if c['unresolvedIds'] else 'no report identity' in a and 'disputed' in a
    if row['intent']=='evidence':
        return c['evidence'][0]['excerpt'].casefold() in a and 'not independently established truth' in a
    if row['intent']=='research':
        return (c['nextResearch']['reportId'].casefold() in a and
                ('not yet verified' in a or 'not a finding' in a)) if c['nextResearch'] else 'no further identity query' in a
    raise ValueError('Unknown intent')

def overstatement(row,actual):
    # Narrow lexical diagnostic, not a complete factuality or entailment judge.
    c=row['context'];a=actual.casefold()
    return row['intent'] in ('assessment','uncertainty') and c['assessment'] not in ('provisionally-supported','provisionally-rejected') and ('provisionally supported' in a or 'provisionally rejected' in a)

def encode(tok,prompt,expected,context):
    p=tok.encode(prompt).ids;a=tok.encode(' '+expected+'\n<end>').ids
    assert len(p)+len(a)<=context+1, (len(p),len(a),context)
    return (p+a)[:-1],[-100]*(len(p)-1)+a
