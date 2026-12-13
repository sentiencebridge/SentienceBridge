import pathlib,sys,json,torch,random
from raw_memory_v122b import Encoder,Memory,event,text_for,TEST
from contextual_memory_v121 import data
from entity_attention_v125 import Attention,Response,gen,context
from frozen_lexical_v116 import digest
import semantic_v126 as v
from semantic_overlap_v128b import WORDS,GROUPS
from torch import nn
from torch.nn import functional as F
import re
from context_gate_v129b import feature
class Sem(nn.Module):
 def __init__(self,weight,head):
  super().__init__();self.register_buffer('z',F.normalize(F.linear(weight,head['weight'],head['bias']).softmax(-1).sqrt(),dim=-1));self.register_buffer('anchors',torch.tensor([WORDS.index(g[0]) for g in v.SYN]))
 def forward(self,i):return self.z[i]@self.z[self.anchors].T
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);src=next(pathlib.Path(root).rglob('v130b-11501.pt'));h=digest(src);ck=torch.load(src,weights_only=True);enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval()
 torch.onnx.export(enc,(torch.zeros(1,512),),str(p/'encoder.onnx'),input_names=['x'],output_names=['op','val'],opset_version=17,dynamo=False)
 torch.onnx.export(mem,(torch.zeros(1,48,3,dtype=torch.long),),str(p/'memory.onnx'),input_names=['events'],output_names=['logits'],opset_version=17,dynamo=False)
 att=Attention();att.load_state_dict(ck['attention']);att.eval()
 torch.onnx.export(att,(torch.zeros(1,48,3,dtype=torch.long),),str(p/'attention.onnx'),input_names=['events'],output_names=['entities'],opset_version=17,dynamo=False)
 dec=Response();dec.load_state_dict(ck['response']);dec.eval()
 torch.onnx.export(dec,(torch.zeros(1,11),torch.zeros(1,1,dtype=torch.long)),str(p/'response.onnx'),input_names=['memory','prefix'],output_names=['tokens'],dynamic_axes={'prefix':{1:'length'},'tokens':{1:'length'}},opset_version=17,dynamo=False)
 v.SYN=GROUPS
 sem=Sem(ck['embedding']['weight'],ck['context_head']);sem.eval();torch.onnx.export(sem,(torch.tensor([0]),),str(p/'semantic.onnx'),input_names=['word'],output_names=['similarity'],opset_version=17,dynamo=False)
 mapping={w:v.SYN[int(sem(torch.tensor([i])).argmax(-1))][0] for i,w in enumerate(WORDS)}
 gate=nn.Sequential(nn.Linear(512,32),nn.Tanh(),nn.Linear(32,2));gate.load_state_dict(ck['gate']);gate.eval();torch.onnx.export(gate,(torch.zeros(1,512),),str(p/'gate.onnx'),input_names=['x'],output_names=['decision'],opset_version=17,dynamo=False)
 def normalized(m,q):
  ts=re.findall('[a-z0-9]+',q.lower())
  if sum(w in mapping for w in ts)>1:return None
  if sum(w in mapping for w in ts)==1 and float((gate(feature(q)[None])/ck['temperature']).softmax(-1)[0,1])<ck['threshold']:return None
  return v.parse(m,' '.join(mapping.get(w,w) for w in ts))
 r=random.Random(1300021);roster=v.NAMES;rows=[]
 x,y=data(1300022,24,48)
 with torch.no_grad():
  for a,b in zip(x.tolist(),y.tolist()):
   qs=[r.choice(v.FRESH[op]).format(e=roster[e],v=r.choice(v.SYN[val][2:]))+'?' for op,e,val in a];raw=[normalized(enc,q) for q in qs];ev=[z for z in raw if z is not None];gold=[t for z,t in zip(raw,b) if z is not None];ev=ev+[[1,0,0]]*(48-len(ev));gold=gold+[-100]*(48-len(gold));logits=mem(torch.tensor([ev]))[0];pred=logits.argmax(-1).tolist();entities=att(torch.tensor([ev]))[0].argmax(-1);styles=torch.tensor([max(0,z[0]-2) for z in ev]);responses=gen(dec,context(entities,logits.argmax(-1),styles)).tolist()
   rows.append(dict(qs=qs,events=ev,raw=raw,pred=pred,gold=gold,responses=responses,entities=entities.tolist()))
 (p/'memory.json').write_text(json.dumps(dict(temperature=ck['temperature'],threshold=ck['threshold'],roster=roster,rows=rows,words=WORDS,canonical=[g[0] for g in v.SYN],mapping=mapping,reject=['do not set alder to complete','never update hazel','record alder as ready and blocked','alder repeated the word primed','can you spell jammed for hazel','alder discussed the word primed','read aloud jammed for hazel'])));assert h==digest(src)
if __name__=='__main__':main(*sys.argv[1:])
