"""Export learned V106b semantic parser; parity fixture retains held-out combinations."""
import json,pathlib,sys,torch
import semantic_composition_v106b as m
def main(root):
 torch.set_num_threads(2);root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
 model=m.train(9701);torch.onnx.export(model,torch.zeros((1,16),dtype=torch.long),str(root/'semantic.onnx'),input_names=['tokens'],output_names=['operation','address'],opset_version=17,dynamo=False)
 rows=[dict(q=q,tokens=m.tokens(q),expected=list(m.parse(model,q))) for q,_,_ in m.rows(True)]
 (root/'semantic.json').write_text(json.dumps(dict(vocab=m.VOC,rows=rows)))
if __name__=='__main__':main(sys.argv[1])
