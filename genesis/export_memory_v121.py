import pathlib,sys,json,torch
from contextual_memory_v121 import Memory,data
from frozen_lexical_v116 import digest
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);src=next(pathlib.Path(root).rglob('v121-11501.pt'));h=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True);m=Memory();m.load_state_dict(ck['memory']);m.eval()
 # Fixed sequence length deliberately avoids falsely advertising dynamic axes.
 torch.onnx.export(m,(torch.zeros(1,48,3,dtype=torch.long),),str(p/'memory.onnx'),input_names=['events'],output_names=['logits'],opset_version=17,dynamo=False)
 x,y=data(983271,24,48)
 with torch.no_grad():rows=[dict(events=a.tolist(),expected=m(a[None]).argmax(-1)[0].tolist(),gold=b.tolist()) for a,b in zip(x,y)]
 (p/'memory.json').write_text(json.dumps(rows));assert h==digest(src)
if __name__=='__main__':main(*sys.argv[1:])
