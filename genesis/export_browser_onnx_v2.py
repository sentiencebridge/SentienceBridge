"""Export the actual frozen Genesis model to a fixed-shape portable graph.
Right padding is permitted only if causal-prefix parity is verified.
No upload to public storage or changes to production.
"""
import hashlib,json,sys,time,shutil
from pathlib import Path
import numpy as np
import torch,onnx,onnxruntime as ort
from local_chat import load,generate,format_request
from torch import nn
from portable_span_gate import PortableSpanGateGenesis

class LastPosition(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
    def forward(self,tokens,position):
        logp,_=self.model(tokens)
        return torch.index_select(logp[0],0,position)

def logaddexp_symbolic(g,a,b):
    # All inputs to the two Genesis mixtures are finite (probabilities clamped).
    m=g.op('Max',a,b)
    return g.op('Add',m,g.op('Log',g.op('Add',g.op('Exp',g.op('Sub',a,m)),g.op('Exp',g.op('Sub',b,m)))))

@torch.no_grad()
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    m,tok=load(next(root.rglob('control_contextual_query.pt')),next(root.rglob('tokenizer.json')))
    m.eval()
    portable=PortableSpanGateGenesis(m.config);portable.boundary_id=m.boundary_id;portable.end_question_id=m.end_question_id;portable.load_state_dict(m.state_dict(),strict=True);portable.eval()
    length=m.config.context;vocab=m.config.vocab_size
    wrap=LastPosition(portable).eval()
    torch.onnx.register_custom_op_symbolic('aten::logaddexp',logaddexp_symbolic,17)
    graph=out/'genesis.onnx'
    torch.onnx.export(wrap,(torch.tensor([[*tok.encode(format_request('My name is Tavi Nolu.','What is my name?')).ids]+[0]*(length-len(tok.encode(format_request('My name is Tavi Nolu.','What is my name?')).ids))],dtype=torch.long),torch.tensor([length//2],dtype=torch.long)),str(graph),input_names=['tokens','position'],output_names=['logp'],opset_version=17,dynamo=False,do_constant_folding=True)
    onnx.checker.check_model(str(graph))
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    sess=ort.InferenceSession(str(graph),sess_options=opts,providers=['CPUExecutionProvider'])
    prompts=[('My name is Tavi Nolu.','What is my name?'),('I enjoy reading ancient maps.','What do I enjoy doing?'),('Sulo owns a ball. Sulo gives the ball to Karo.','Who owns the ball now?'),('','What is the meaning of life?'),('My friend is called Nemi Zaru. I am called Feno Rami.','What is my name?'),('I like fresh apple salad.','What is my favorite food?')]
    cases=[];maxerr=0.;maxpad=0.;steps=0
    for ctx,q in prompts:
        p=format_request(ctx,q);ids=tok.encode(p).ids;assert len(ids)+24<=length
        tokens=ids[:];generated=[];vectors=[];start=time.perf_counter()
        for _ in range(24):
            x=torch.tensor([tokens],dtype=torch.long);padded=torch.zeros((1,length),dtype=torch.long);padded[0,:len(tokens)]=x[0]
            pos=torch.tensor([len(tokens)-1],dtype=torch.long)
            original=m(x)[0][0,-1].numpy()
            fixed=wrap(padded,pos).numpy()[0]
            actual=sess.run(['logp'],{'tokens':padded.numpy(),'position':pos.numpy()})[0][0]
            assert np.isfinite(actual).all()
            maxpad=max(maxpad,float(np.max(np.abs(original-fixed))))
            maxerr=max(maxerr,float(np.max(np.abs(original-actual))))
            assert np.allclose(original,fixed,atol=.003,rtol=.0005),'causal padding changed logits'
            if not np.allclose(original,actual,atol=.003,rtol=.0005):
                ix=int(np.argmax(np.abs(original-actual)));print(json.dumps(dict(diagnostic='onnx_mismatch',question=q,step=len(generated),max_error=float(np.max(np.abs(original-actual))),max_portable_error=float(np.max(np.abs(original-fixed))),token=ix,reference=float(original[ix]),onnx=float(actual[ix]),reference_top=int(original.argmax()),onnx_top=int(actual.argmax()),mass_reference=float(np.exp(original).sum()),mass_onnx=float(np.exp(actual).sum()))),flush=True)
                raise AssertionError('ONNX numeric mismatch')
            nxt=int(actual.argmax());assert nxt==int(original.argmax()),'greedy token mismatch'
            vectors.append(dict(ids=tokens[:],next=nxt));steps+=1
            tokens.append(nxt);generated.append(nxt)
            decoded=tok.decode(generated)
            if any(s in decoded for s in ('<end>','\nHuman:','\nGenesis:')):break
        actual=tok.decode(generated).split('<end>',1)[0].split('\nHuman:',1)[0].split('\nGenesis:',1)[0].strip()
        assert actual==generate(m,tok,p)['answer']
        cases.append(dict(context=ctx,question=q,prompt=p,prompt_ids=ids,generated_ids=generated,answer=actual,vectors=vectors,native_ms=round((time.perf_counter()-start)*1000)))
    tok.save(str(out/'tokenizer.json'))
    digest=hashlib.sha256(graph.read_bytes()).hexdigest()
    meta=dict(protocol='genesis-onnx-v2',context=length,vocab=vocab,parameters=sum(p.numel() for p in m.parameters()),model_bytes=graph.stat().st_size,sha256=digest,padding_id=0,opset=17,steps=steps,max_logp_error=maxerr,max_padding_error=maxpad,answers=[{k:v for k,v in row.items() if k not in ('vectors','prompt_ids','generated_ids','prompt')} for row in cases],caveat='Equivalent one-hot copy accumulation; exact greedy parity on six bounded fixtures, not a general equivalence proof or device performance claim. Native ONNX CPU and right-padded PyTorch compared with original unpadded PyTorch. No production access or public model upload.')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2));(out/'fixtures.json').write_text(json.dumps(cases))
    print(json.dumps(meta),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
