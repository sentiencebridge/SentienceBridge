"""Strict packet consistency checks; not verification of external truth."""
from cognitive_prompt_v3 import short_answer

def normalized(s):
    return ' '.join(s.casefold().split())
def checked_response(row,generated,allow_fallback=False):
    if not row['context'].get('complete'):
        return dict(answer=None,mode='abstain',provenance=[])
    expected=short_answer(row)
    mode='neural' if normalized(generated)==normalized(expected) else ('symbolic' if allow_fallback else 'abstain')
    answer=generated if mode=='neural' else expected if mode=='symbolic' else None
    packet=row['context']
    if mode=='abstain':ids=[]
    elif row['intent']=='evidence':ids=[packet['evidence'][0]['id']]
    elif row['intent']=='research':ids=[packet['nextResearch']['reportId']] if packet['nextResearch'] else []
    elif row['intent']=='uncertainty':ids=packet['unresolvedIds'][:]
    else:ids=[r['id'] for r in packet['evidence']]
    return dict(answer=answer,mode=mode,provenance=ids)
