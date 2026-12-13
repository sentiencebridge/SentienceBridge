"""Export G4 for fixed-context browser inference and compare actual generated text."""
import sys,json,pathlib,torch,hashlib
from generative_v147 import LM,words
def main(root,out):
 torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 src=next(pathlib.Path(root).rglob('g4-14701.pt'));before=hashlib.sha256(src.read_bytes()).hexdigest();ck=torch.load(src,weights_only=True);vocab=ck['vocab'];ix={w:i for i,w in enumerate(vocab)};m=LM(len(vocab),ck['dim'],ck['context']);m.load_state_dict(ck['state']);m.eval()
 torch.onnx.export(m,(torch.zeros(1,64,dtype=torch.long),),str(p/'g4.onnx'),input_names=['tokens'],output_names=['logits'],opset_version=17,dynamo=False)
 def run(q):
  ids=[2]+[ix.get(w,1) for w in words(q)]+[3];out=[]
  for _ in range(24):
   z=ids[-64:];x=torch.tensor([z+[0]*(64-len(z))]);zlog=m(x)[0,len(z)-1].clone();zlog[:4]=-float('inf');t=int(zlog.argmax())
   if t==4:break
   out.append(t);ids.append(t)
  return out
 with torch.no_grad():
  prompts=['hello','who are you?','are you conscious?','i am happy','alder found a blue lantern in the forest. what did alder find?','mira moved from the grove to the tower. where are they now?','what is the meaning of life?','fern stayed at the river. tell me the place.','alder stayed at the grove. later alder was at the village. tell me the current place.']
  rows=[dict(prompt=q,tokens=run(q)) for q in prompts]
  from generative_v147 import NAMES,PLACES
  counter=[]
  for n in NAMES:
   for i,old in enumerate(PLACES):
    for j,new in enumerate(PLACES):
     if j in [i,(i+3)%8]:continue
     q=f'{n} started at the {old}. next {n} arrived at the {new}. report the latest location.';tokens=run(q);expected=' '.join(words(f'{n} is now at the {new}.'));text=' '.join(vocab[t] for t in tokens);counter.append(dict(prompt=q,tokens=tokens,expected=expected,correct=text==expected))
  print(json.dumps(dict(protocol='genesis-g4-counterfactual-destination',n=len(counter),correct=sum(r['correct'] for r in counter),authority=False)),flush=True)
  rows+=counter[::48]
  from generative_v150 import data
  _,heldout,novel,updates,_=data()
  for group in [heldout,novel,updates]:
   rows += [dict(prompt=q,tokens=run(q)) for q,a in group[::16]]
 (p/'g4.json').write_text(json.dumps(dict(vocab=vocab,context=64,rows=rows,sha256=hashlib.sha256((p/'g4.onnx').read_bytes()).hexdigest())))
 assert hashlib.sha256(src.read_bytes()).hexdigest()==before
if __name__=='__main__':main(*sys.argv[1:])
