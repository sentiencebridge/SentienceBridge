import pathlib,sys,json,torch,random
from raw_memory_v122b import Encoder,Memory,event,text_for,TEST
from contextual_memory_v121 import data
from entity_copy_v124 import CopyResponse,decode,context
from frozen_lexical_v116 import digest
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);src=next(pathlib.Path(root).rglob('v124-11501.pt'));h=digest(src);ck=torch.load(src,weights_only=True);enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval()
 torch.onnx.export(enc,(torch.zeros(1,512),),str(p/'encoder.onnx'),input_names=['x'],output_names=['op','val'],opset_version=17,dynamo=False)
 torch.onnx.export(mem,(torch.zeros(1,48,3,dtype=torch.long),),str(p/'memory.onnx'),input_names=['events'],output_names=['logits'],opset_version=17,dynamo=False)
 dec=CopyResponse();dec.load_state_dict(ck['copy_response']);dec.eval()
 torch.onnx.export(dec,(torch.zeros(1,11),torch.zeros(1,1,dtype=torch.long)),str(p/'response.onnx'),input_names=['memory','prefix'],output_names=['tokens'],dynamic_axes={'prefix':{1:'length'},'tokens':{1:'length'}},opset_version=17,dynamo=False)
 r=random.Random(772001);roster=['atlas','birch','cypress','dahlia'];rows=[]
 x,y=data(772002,20,48)
 with torch.no_grad():
  for a,b in zip(x.tolist(),y.tolist()):
   qs=[text_for(r,TEST,roster,*z) for z in a];ev=[event(enc,q,roster) for q in qs];assert all(z is not None for z in ev);logits=mem(torch.tensor([ev]))[0];pred=logits.argmax(-1).tolist();focus=0;cx=[]
   for op,e,val in ev:
    if op<2:focus=e
    cx.append((e if op==2 else focus,max(0,op-2)))
   c=torch.tensor(cx);responses=decode(dec,context(c[:,0],logits.argmax(-1),c[:,1])).tolist()
   rows.append(dict(qs=qs,events=ev,pred=pred,gold=b,responses=responses))
 (p/'memory.json').write_text(json.dumps(dict(roster=roster,rows=rows,reject=['do not set atlas to complete','never update birch','tell me a story'])));assert h==digest(src)
if __name__=='__main__':main(*sys.argv[1:])
