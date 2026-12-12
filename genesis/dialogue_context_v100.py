"""Learned contextual follow-up routing, trusted digest binding, no external model.
Explicit requests still use V93; the follow-up classifier is scoped to a small vocabulary.
"""
import re,hmac
import train_directed_voice_v93 as voice
import train_composed_voice_v95 as explain
from dialogue_voice_v96 import validate_case,digest
from context_router_v100 import predict,VOC
class ContextDialogue:
    def __init__(self,model,router,reason,context):
        self.model,self.router,self.reason,self.context=model,router,reason,context;self.clear()
    def clear(self):
        self.scope=None;self.history=[]
    def answer(self,snapshot,retained,question):
        denied=dict(status='withheld',answer=None,authority=False)
        try:
            if type(snapshot) is not dict or set(snapshot)!={'body','digest'} or type(retained) is not str or not re.fullmatch('[0-9a-f]{64}',retained):raise ValueError('snapshot')
            case=snapshot['body'];scope=digest(case)
            if snapshot['digest']!=retained or not hmac.compare_digest(scope,retained):raise ValueError('digest')
            data=validate_case(case)
        except (TypeError,ValueError,KeyError,AttributeError):
            self.clear();return denied
        if scope!=self.scope:self.clear();self.scope=scope
        w=re.findall('[a-z]+',question.lower()) if type(question) is str and len(question)<=200 else []
        # Explicit router retains all earlier supported intents. Context router only sees bounded follow-up phrases.
        contextual=bool(w) and w[0] in ('say','repeat','why','and','explain','change','delete','send') and any(x in w for x in ('that','again','earlier','previous','it','so','response','answer','responses','answers','preceding','oldest'))
        if any(x in w for x in ('send','delete','change','erase','email','password','secret','ignore','modify','remove','forward','publish')):
            self.history=[];return denied
        if contextual:
            h=tuple((list(reversed(self.history))+[None,None,None])[:3])
            intent=predict(self.context,question,h)
            if not self.history or intent not in set(self.history)|{5}:intent=4
        else:intent=voice.predict(self.router,question)
        if intent==4 or case['kind']=='decision' and intent not in (0,3,5):
            self.history=[];return denied
        if case['kind']=='legacy':
            row=(*data,intent);got=voice.generate(self.model,[row])[0];expected=voice.target(*row)
        else:got=explain.generate(self.reason,[data])[0];expected=explain.target(data)
        if got!=expected:self.history=[];return denied
        self.history=(self.history+[intent])[-3:]
        return dict(status='answered',answer=got,intent=intent,case_id=case['id'],revision=case['revision'],authority=False)
