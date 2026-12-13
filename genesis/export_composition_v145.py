"""V131b compositional ONNX diagnostic; actual held-out text and Python token parity."""
import sys,pathlib,json,torch,random
from composition_v134 import Parse,Decode,Memory,Attention,feature,ctx,generate,answer,NAMES,ATTR,VALUES,TEST
from frozen_lexical_v116 import digest
from paraphrase_learning_v135 import UNSEEN
from composition_learning_v136 import NEW,NOVEL
from semantic_selective_v137 import VA,FRESH,TESTNEG
from isolated_values_v138b import ValueOnly
from factorized_values_v138 import NOVEL138
from isolated_intent_v139 import IntentOnly,TEST139
from rehearsal_intent_v140 import IntentOnly140,TEST140
from structural_intent_v141 import Structural,structure,LEX,TEST141
from structural_intent_v142 import TEST142
from structural_intent_v143 import TEST143,negatives
from structural_intent_v144 import Roles144,Prior143,TEST144
from structural_intent_v145 import Roles145,TEST145
class Consensus(torch.nn.Module):
 def __init__(self,ck):
  super().__init__();self.old=torch.nn.Sequential(torch.nn.Linear(1024,64),torch.nn.ReLU(),torch.nn.Linear(64,2));self.new=torch.nn.Sequential(torch.nn.Linear(1024,64),torch.nn.ReLU(),torch.nn.Linear(64,2));self.old.load_state_dict(ck['support_gate143']);self.new.load_state_dict(ck['support_gate145']);self.oldcut=ck['old_gate_cut145'];self.cut=ck['support_threshold145']
 def forward(self,x):
  yes=(self.old(x).softmax(-1)[:,1]>=self.oldcut)&(self.new(x).softmax(-1)[:,1]>=self.cut);return torch.stack((torch.zeros_like(yes,dtype=torch.float32),torch.where(yes,10.,-10.)),dim=-1)
class Residual142(torch.nn.Module):
 def __init__(self,base):super().__init__();self.base=base;self.h=torch.nn.Sequential(torch.nn.Linear(512,96),torch.nn.ReLU(),torch.nn.Linear(96,4))
 def forward(self,x,s):
  o,a,e,v=self.base(x,s);return o+self.h(s),a,e,v
from support_contrast_v136b import build,other
from write_isolation_v133 import Memory133
def main(root,out,seed):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);src=next(pathlib.Path(root).rglob(f'v145-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True)
 m=Roles145(Roles144(Prior143(Structural(IntentOnly140(IntentOnly(ValueOnly(Parse())))))));m.load_state_dict(ck['structure145']);m.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
 torch.onnx.export(m,(torch.zeros(1,512),torch.zeros(1,512)),str(p/'composition-parser.onnx'),input_names=['x','structure'],output_names=['op','attribute','entity','value'],opset_version=17,dynamo=False)
 torch.onnx.export(d,(torch.zeros(1,15),torch.zeros(1,9,dtype=torch.long)),str(p/'composition-decoder.onnx'),input_names=['memory','prefix'],output_names=['tokens'],opset_version=17,dynamo=False)
 torch.onnx.export(mem,(torch.zeros(1,64,3,dtype=torch.long),),str(p/'composition-memory.onnx'),input_names=['events'],output_names=['logits'],opset_version=17,dynamo=False)
 torch.onnx.export(att,(torch.zeros(1,64,3,dtype=torch.long),),str(p/'composition-attention.onnx'),input_names=['events'],output_names=['entities'],opset_version=17,dynamo=False)
 gate=Consensus(ck);gate.eval()
 torch.onnx.export(gate,(torch.zeros(1,1024),),str(p/'composition-gate.onnx'),input_names=['x'],output_names=['logits'],opset_version=17,dynamo=False)
 valid=build(TEST145,True);bad=negatives(valid,['under no conditions ','do not perform the following: '],['cancel the update for {e} {a}','paint a picture of {e}','destroy the {a} field for {e}']);gate_rows=[dict(raw=q,expected=bool(gate(torch.cat((feature(q),structure(q)))[None]).softmax(-1)[0,1]>=.5),valid=q in valid) for q in valid+bad]
 rows=[];r=random.Random(145777+int(seed))
 with torch.no_grad():
  for _ in range(6):
   raw=[];gold=[];state=[[4]*4 for _ in range(4)];focus=0
   for t in range(64):
    op=r.randrange(4);e=r.randrange(4);a=r.randrange(4);v=r.randrange(4)
    if t<16:op=0;e=t%4;a=t//4
    if op==0:state[a][e]=v
    if op<2:focus=e
    ref=e if op==2 else focus
    raw.append(r.choice((TEST if _<2 else FRESH if _<4 else TEST145)[op]).format(e=NAMES[e],a=NEW[a] if _>=4 and (e+a)%2 else ATTR[a],v=VA[a][v] if _>=4 and (e+v)%2 else VALUES[a][v]));gold.append(answer(ref,a,state[a][ref],op-2)[1:] if op>=2 else None)
   x=torch.stack([feature(q) for q in raw]);ev=torch.stack([z.argmax(-1) for z in m(x,torch.stack([structure(q) for q in raw]))],1)[None];op,at,e,v=ev.unbind(-1);banks=[]
   for a in range(4):
    bo=torch.where((op==0)&(at!=a),1,op);banks.append(torch.stack((bo,torch.where(op==3,0,e),torch.where(bo==0,v,0)),dim=-1))
   refs=att(banks[0]).argmax(-1);vs=torch.stack([mem(z).argmax(-1) for z in banks],-1);pred=[]
   for t in range(64):
    o,a,_,_=ev[0,t].tolist();pred.append(generate(d,ctx(torch.tensor([refs[0,t]]),torch.tensor([a]),torch.tensor([vs[0,t,a]]),torch.tensor([o-2])))[0].tolist() if o>=2 else None)
   rows.append(dict(raw=raw,events=ev[0].tolist(),gold=gold,pred=pred))
 (p/'composition.json').write_text(json.dumps(dict(rows=rows,roster=NAMES,vocab=ck['composition_vocab'],gate_rows=gate_rows,gate_threshold=.5,structure_lexicon=LEX)));assert digest(src)==h
if __name__=='__main__':main(*sys.argv[1:])
