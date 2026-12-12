"""Bounded stateful Genesis interface: unchanged V93 and V95 neural components.
Legacy packets and rule decisions remain separate; no inferred link between archives.
Memory stores only last successful intent for the current trusted case snapshot.
"""
import copy,hashlib,json,re
import train_directed_voice_v93 as voice
import train_composed_voice_v95 as explain
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def validate_case(case):
    if type(case) is not dict or set(case)!={'id','revision','kind','data'} or type(case['id']) is not str or not re.fullmatch('[a-z0-9-]{1,40}',case['id']) or type(case['revision']) is not int or case['revision']<1:raise ValueError('case identity')
    d=case['data']
    if case['kind']=='legacy':
        if type(d) is not list or len(d)!=3 or any(type(v) is not int for v in d) or tuple(d) not in voice.ALL:raise ValueError('legacy packet')
        return tuple(d)
    if case['kind']!='decision' or type(d) is not dict or set(d)!={'reports','anchors','record'}:raise ValueError('decision packet')
    r,a,p=d['reports'],d['anchors'],d['record'];row=explain.encode_record(p);k=p['required']
    if type(r) is not list or len(r)!=3 or any(type(v) is not int or not 0<=v<=4 for v in r):raise ValueError('reports')
    if type(a) is not list or len(a)!=3 or any(type(x) is not dict or set(x)!={'available','value'} or type(x['available']) is not bool or type(x['value']) is not int or not 0<=x['value']<=4 for x in a):raise ValueError('anchors')
    if k is None:expected=('no_policy',None,False)
    elif len(set(r))!=1:expected=('disagreement',None,False)
    else:
        expected=('agreement',k,True)
        for i in range(k):
            if not a[i]['available']:expected=('missing',i+1,False);break
            if a[i]['value']!=r[0]:expected=('conflict',i+1,False);break
    if expected!=(p['reason'],p['anchor'],p['accepted']):raise ValueError('decision mismatch')
    return row
class Dialogue:
    def __init__(self,model,router,reason):
        self.model,self.router,self.reason=model,router,reason;self.clear()
    def clear(self):
        self.scope=None;self.last=None
    def answer(self,case,question):
        try:
            data=validate_case(case);scope=digest(case)
        except (TypeError,ValueError,KeyError):
            self.clear();return dict(status='withheld',answer=None,authority=False)
        if self.scope!=scope:self.last=None;self.scope=scope
        q=' '.join(re.findall('[a-z]+',question.lower())) if type(question) is str and len(question)<=200 else ''
        if q in ('why','why is that','and why','why so'):
            intent=5 if self.last in (0,3,5) else 4
        elif q in ('again','say that again','repeat that','could you repeat that'):
            intent=self.last if self.last is not None else 4
        else:intent=voice.predict(self.router,question)
        if intent==4 or case['kind']=='decision' and intent not in (0,3,5):
            self.last=None;return dict(status='withheld',answer=None,authority=False)
        if case['kind']=='legacy':
            row=(*data,intent);got=voice.generate(self.model,[row])[0];expected=voice.target(*row)
        else:
            got=explain.generate(self.reason,[data])[0];expected=explain.target(data)
        if got!=expected:
            self.last=None;return dict(status='withheld',answer=None,authority=False)
        self.last=intent
        return dict(status='answered',answer=got,intent=intent,case_id=case['id'],revision=case['revision'],authority=False)
