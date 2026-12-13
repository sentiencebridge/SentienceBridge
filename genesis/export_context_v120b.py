import sys,pathlib,json,torch
from contextual_dialogue_v120b import Context,vec,TRAIN,TEST
from frozen_lexical_v116 import digest
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);src=next(pathlib.Path(root).rglob('v120b-11501.pt'));before=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True);m=Context();m.load_state_dict(ck['context_state']);m.eval()
 torch.onnx.export(m,(torch.zeros(1,512),),str(p/'context.onnx'),input_names=['x'],output_names=['logits'],opset_version=17,dynamo=False)
 qs=[q for q,_ in TRAIN+TEST]+['please report its status','which evidence should i check for the other entity','report the condition of the former']
 rows=[dict(q=q,x=vec(q).tolist(),expected=int(m(vec(q)[None]).argmax(-1))) for q in qs]
 (p/'context.json').write_text(json.dumps(rows));assert before==digest(src)
if __name__=='__main__':main(*sys.argv[1:])
