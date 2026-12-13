"""Export fixed-shape grounded Genesis V108 decoder for local game inference."""
import pathlib,sys,json,torch
import grounded_npc_v108 as m
def main(root):
 torch.set_num_threads(2);root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
 model=m.train(9701)
 x=torch.tensor([m.encode('mira','active','one','what is my quest')]);y=torch.full((1,8),m.P,dtype=torch.long);y[0,0]=m.B
 torch.onnx.export(model,(x,y),str(root/'npc.onnx'),input_names=['context','prefix'],output_names=['logits'],opset_version=17,dynamo=False)
 rows=[dict(x=x,expected=m.generate(model,x),case=meta) for x,_,meta in m.rows(True)]
 (root/'npc-vocab.json').write_text(json.dumps(dict(vocab=m.VOC,names=m.NAMES,states=m.STATES,counts=m.COUNTS,questions=m.QUESTIONS,rows=rows)))
if __name__=='__main__':main(sys.argv[1])
