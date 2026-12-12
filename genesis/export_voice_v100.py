"""Export actual existing V93 and V95 neural generators, with recurrent state explicit."""
import json,pathlib,sys,torch
from torch import nn
import train_directed_voice_v93 as v
import train_composed_voice_v95 as e
class Step(nn.Module):
    def __init__(self,m):super().__init__();self.m=m
    def forward(self,x,y,h,first):
        z=torch.tanh(self.m.enc(x));h=h*(1-first)+z.unsqueeze(0)*first
        o,h=self.m(x,y,h);return o[:,0,:],h
def export(root,name,m,features,vocab,rows,expected,python):
    x=features(rows);step=Step(m).eval()
    torch.onnx.export(step,(x[:1],torch.ones((1,1),dtype=torch.long),torch.zeros((1,1,64)),torch.ones(1)),str(root/(name+'.onnx')),input_names=['fields','token','hidden','first'],output_names=['logits','next_hidden'],dynamic_axes={'fields':{0:'batch'},'token':{0:'batch'},'hidden':{1:'batch'},'logits':{0:'batch'},'next_hidden':{1:'batch'}},opset_version=17,dynamo=False)
    return dict(vocab=vocab,features=x.tolist(),expected=expected,python=python)
def main(root):
    torch.set_num_threads(2);root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
    m,c=v.train(9201);n=e.train(9401)
    rows=[(*r,i) for r in [r for r in v.ALL if v.split(r)][::19] for i in (0,1,2,3,5)]
    a=export(root,'voice',m,v.features,v.VOCAB,rows,[v.target(*r) for r in rows],v.generate(m,rows))
    records=sorted(e.ALL);parts=[p for r in records for p in e.plan(r)]
    b=export(root,'explain',n,e.features,e.VOCAB,parts,[s for r in records for s in e.supervision(r)],None);b['counts']=[len(e.plan(r)) for r in records];b['assembled_expected']=[e.target(r) for r in records];b['assembled_python']=e.generate(n,records)
    (root/'voice-fixture.json').write_text(json.dumps(dict(voice=a,explain=b)))
if __name__=='__main__':main(sys.argv[1])
