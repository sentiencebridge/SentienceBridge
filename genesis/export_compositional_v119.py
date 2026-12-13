"""Export frozen V119 classifier and decoder, with raw-text parity fixtures."""
import sys,json,pathlib,torch
from torch import nn
import compositional_intent_v119 as v
import subword_intent_v118 as old
from semantic_intent_v117 import Semantic,decoder_hash
from multitask_language_v115b import VOC,P,B,E,features
from frozen_lexical_v116 import digest
class Decoder(nn.Module):
 def __init__(self,m):super().__init__();self.m=m
 def forward(self,context,prefix):
  h=self.m.enc(context).unsqueeze(0);z,_=self.m.gru(self.m.emb(prefix),h);return self.m.out(z)
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 src=next(pathlib.Path(root).rglob('v119-11501.pt'));before=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True)
 m=v.Compositional();m.load_state_dict(ck['state_dict']);m.eval()
 d=Semantic();d.load_state_dict(ck['decoder_state']);d.eval();assert decoder_hash(d)==ck['decoder_sha256']
 torch.onnx.export(m,(torch.zeros(1,v.D+2),),str(p/'lexical.onnx'),input_names=['x'],output_names=['intent','scope','order'],opset_version=17,dynamo=False)
 prefix=torch.full((1,12),P,dtype=torch.long);prefix[0,0]=B
 torch.onnx.export(Decoder(d),(torch.zeros(1,13),prefix),str(p/'decoder.onnx'),input_names=['context','prefix'],output_names=['logits'],opset_version=17,dynamo=False)
 cases=v.dataset(v.FRESH_TEST,v.ROOTS);rows=[]
 for q in cases:
  k,a,c=v.predict(m,q,ck['threshold']);r=dict(q=q,vector=v.vec(q).tolist(),intent=k,order=a,confidence=c,cases=[])
  if k!=3:
   for n in (features(8,3,(1,1)),features(1,1,(0,2)),features(1,1,(1,1))):r['cases'].append(dict(n=n,expected=old.decode(d,k,a,n)))
  rows.append(r)
 assert before==digest(src) and decoder_hash(d)==ck['decoder_sha256']
 (p/'lexical.json').write_text(json.dumps(dict(rows=rows,threshold=ck['threshold'],dimension=v.D,vocab=VOC,pad=P,bos=B,eos=E)))
if __name__=='__main__':main(*sys.argv[1:])
