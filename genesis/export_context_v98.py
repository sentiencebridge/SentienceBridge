"""Temporary ONNX CPU parity test for the learned context classifier only."""
import tempfile, pathlib,json,torch,numpy as np
import onnxruntime as ort
from context_router_v98 import train,VOC,TRAIN,HELD,feat
def main():
    torch.set_num_threads(2);m=train(9701);q=[q for g in TRAIN+HELD for q in g];x=torch.tensor([feat(s) for s in q])
    with tempfile.TemporaryDirectory() as d:
        path=str(pathlib.Path(d)/'context.onnx')
        torch.onnx.export(m,x[:1],path,input_names=['features'],output_names=['logits'],dynamic_axes={'features':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
        session=ort.InferenceSession(path,providers=['CPUExecutionProvider'])
        a=m(x).detach().numpy();b=session.run(None,{'features':x.numpy()})[0]
        np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-5);assert np.array_equal(a.argmax(-1),b.argmax(-1))
        print(json.dumps(dict(protocol='context-onnx-v98',rows=len(q),max_abs_error=float(np.max(np.abs(a-b))),bytes=pathlib.Path(path).stat().st_size,authority=False,caveat='CPU ONNX parity only, not browser WASM or owner-only delivery; temporary export removed.')))
if __name__=='__main__':main()
