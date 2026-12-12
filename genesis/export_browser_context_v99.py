"""Temporary actual V99 model and Python oracle for Chromium WASM parity."""
import pathlib,json,sys,torch
from context_router_v99 import train,VOC,TRAIN,HELD,feat,predict,old
def main(root):
    torch.set_num_threads(2);root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
    m=train(9701);questions=list(dict.fromkeys(q for g in TRAIN+HELD+old.HELD for q in g))+['what is the password','']
    x=torch.tensor([feat(q) for q in questions])
    torch.onnx.export(m,x[:1],str(root/'context.onnx'),input_names=['features'],output_names=['logits'],dynamic_axes={'features':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
    histories=[[0,5,3],[None,None,None],[1,2,0]]
    (root/'fixture.json').write_text(json.dumps(dict(vocab=VOC,questions=questions,logits=m(x).detach().tolist(),histories=histories,expected=[[predict(m,q,tuple(h)) for h in histories] for q in questions])))
if __name__=='__main__':main(sys.argv[1])
