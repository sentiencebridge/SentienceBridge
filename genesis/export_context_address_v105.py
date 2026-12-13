"""Export V105 address network with fixed feature width and held-out Python parity fixture."""
import pathlib,sys,json,torch
import context_address_v105 as m
def main(root):
 torch.set_num_threads(2);root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
 model=m.train(9701)
 torch.onnx.export(model,torch.zeros(1,18),str(root/'address.onnx'),input_names=['features'],output_names=['logits'],opset_version=17,dynamo=False)
 rows=[dict(q=t.format(o=o),address=m.address(model,t.format(o=o)),features=m.features(t.format(o=o))) for g in m.ORD for o in g for t in m.HELD]
 (root/'address-fixture.json').write_text(json.dumps(rows))
if __name__=='__main__':main(sys.argv[1])
