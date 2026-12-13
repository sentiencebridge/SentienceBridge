import json,pathlib,sys,torch
import grounded_uncertainty_v111b as m
def main(path):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=pathlib.Path(path);p.mkdir(parents=True,exist_ok=True);model=m.train(9701)
 q,n,_,_=next(m.rows(True));prefix=torch.full((1,8),m.P,dtype=torch.long);prefix[0,0]=m.B
 torch.onnx.export(model,(torch.tensor([q]),torch.tensor([n]),prefix),str(p/'uncertainty.onnx'),input_names=['question','features','prefix'],output_names=['logits'],opset_version=17,dynamo=False)
 rows=[dict(q=q,n=n,expected=m.gen(model,q,n)) for q,n,_,_ in m.rows(True)]
 (p/'uncertainty.json').write_text(json.dumps(dict(vocab=m.VOC,rows=rows)))
if __name__=='__main__':main(sys.argv[1])
