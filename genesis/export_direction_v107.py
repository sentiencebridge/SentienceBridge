import pathlib,json,torch,sys
import semantic_direction_v107 as m
def main(root):
 torch.set_num_threads(2);root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
 model=m.train(9701);torch.onnx.export(model,torch.zeros((1,16),dtype=torch.long),str(root/'direction.onnx'),input_names=['tokens'],output_names=['operation','address','direction'],opset_version=17,dynamo=False)
 rows=[dict(q=q,tokens=m.tokens(q),expected=list(m.parse(model,q))) for q,_ in m.rows(True)]
 (root/'direction.json').write_text(json.dumps(dict(vocab=m.VOC,rows=rows)))
if __name__=='__main__':main(sys.argv[1])
