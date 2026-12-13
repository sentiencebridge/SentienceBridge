import sys,json,pathlib,torch
import grounded_mixed_v113 as m
from frozen_mixed_v114 import load,cases
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);model=load(root,9701)
 q,n,_,_=next(cases());prefix=torch.full((1,12),m.P,dtype=torch.long);prefix[0,0]=m.B
 torch.onnx.export(model,(torch.tensor([q]),torch.tensor([n]),prefix),str(p/'mixed.onnx'),input_names=['question','features','prefix'],output_names=['logits'],opset_version=17,dynamo=False)
 rows=[dict(q=q,n=n,expected=m.gen(model,q,n)) for q,n,_,_ in cases()]
 (p/'mixed.json').write_text(json.dumps(dict(vocab=m.VOC,rows=rows)))
if __name__=='__main__':main(*sys.argv[1:])
