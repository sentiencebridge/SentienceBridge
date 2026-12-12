"""Temporary complete browser dialogue weights; no public release or checkpoint promotion."""
import sys,pathlib,json,torch
import context_router_v104 as c
import train_directed_voice_v93 as v
import train_composed_voice_v95 as e
from export_voice_v100 import export
def main(root):
    torch.set_num_threads(2);root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
    m,router=v.train(9201);n=e.train(9401);context=c.train(9701)
    for name,net,width in [('explicit',router,len(v.QV)),('context',context,len(c.VOC)+5)]:
        torch.onnx.export(net,torch.zeros((1,width)),str(root/(name+'.onnx')),input_names=['features'],output_names=['logits'],opset_version=17,dynamo=False)
    rows=[(*r,i) for r in [r for r in v.ALL if v.split(r)][::19] for i in (0,1,2,3,5)]
    a=export(root,'voice',m,v.features,v.VOCAB,rows,[v.target(*r) for r in rows],v.generate(m,rows))
    records=sorted(e.ALL);parts=[p for r in records for p in e.plan(r)]
    b=export(root,'explain',n,e.features,e.VOCAB,parts,[s for r in records for s in e.supervision(r)],None)
    b['counts']=[len(e.plan(r)) for r in records];b['assembled_expected']=[e.target(r) for r in records];b['assembled_python']=e.generate(n,records)
    (root/'voice-fixture.json').write_text(json.dumps(dict(voice=a,explain=b)))
    (root/'manifest.json').write_text(json.dumps(dict(explicit=v.QV,context=c.VOC,context_features='v104',voice=v.VOCAB,explain=e.VOCAB)))
if __name__=='__main__':main(sys.argv[1])
