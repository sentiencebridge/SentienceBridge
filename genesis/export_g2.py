"""Export G2 for fixed-context browser inference and compare actual generated text."""
import sys,json,pathlib,torch,hashlib
from generative_v147 import LM,words
def main(root,out):
 torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 src=next(pathlib.Path(root).rglob('g2-14701.pt'));before=hashlib.sha256(src.read_bytes()).hexdigest();ck=torch.load(src,weights_only=True);vocab=ck['vocab'];ix={w:i for i,w in enumerate(vocab)};m=LM(len(vocab),ck['dim'],ck['context']);m.load_state_dict(ck['state']);m.eval()
 torch.onnx.export(m,(torch.zeros(1,64,dtype=torch.long),),str(p/'g2.onnx'),input_names=['tokens'],output_names=['logits'],opset_version=17,dynamo=False)
 def run(q):
  ids=[2]+[ix.get(w,1) for w in words(q)]+[3];out=[]
  for _ in range(24):
   z=ids[-64:];x=torch.tensor([z+[0]*(64-len(z))]);t=int(m(x)[0,len(z)-1].argmax())
   if t==4:break
   out.append(t);ids.append(t)
  return out
 with torch.no_grad():
  prompts=['hello','who are you?','are you conscious?','i am happy','alder found a blue lantern in the forest. what did alder find?','mira moved from the grove to the tower. where are they now?','what is the meaning of life?','fern stayed at the river. tell me the place.','alder stayed at the grove. later alder was at the village. tell me the current place.']
  rows=[dict(prompt=q,tokens=run(q)) for q in prompts]
 (p/'g2.json').write_text(json.dumps(dict(vocab=vocab,context=64,rows=rows,sha256=hashlib.sha256((p/'g2.onnx').read_bytes()).hexdigest())))
 assert hashlib.sha256(src.read_bytes()).hexdigest()==before
if __name__=='__main__':main(*sys.argv[1:])
