"""Actual browser autoregressive decoding, no target strings fed to neural generation."""
import pathlib,sys,threading,functools,json
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from playwright.sync_api import sync_playwright
root=pathlib.Path(sys.argv[1]).resolve()
(root/'index.html').write_text('<!doctype html><meta charset="utf-8"><script src="ort.min.js"></script>')
server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(SimpleHTTPRequestHandler,directory=str(root)));threading.Thread(target=server.serve_forever,daemon=True).start();base=f'http://127.0.0.1:{server.server_port}/'
try:
    with sync_playwright() as p:
        b=p.chromium.launch();page=b.new_page();errors=[];external=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        def guard(r):
            if r.request.url.startswith(base):r.continue_()
            else:external.append(r.request.url);r.abort()
        page.route('**/*',guard);page.goto(base)
        result=page.evaluate("""async()=>{
          ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='./';
          const fixture=await (await fetch('voice-fixture.json')).json(),out={};
          for(const name of ['voice','explain']){
            const f=fixture[name],s=await ort.InferenceSession.create(name+'.onnx',{executionProviders:['wasm']}),N=f.features.length,V=f.vocab.length;
            const fields=new ort.Tensor('float32',Float32Array.from(f.features.flat()),[N,f.features[0].length]);
            let h=new ort.Tensor('float32',new Float32Array(N*64),[1,N,64]),y=new BigInt64Array(N).fill(1n),ended=Array(N).fill(false),words=Array.from({length:N},()=>[]);
            for(let t=0;t<32&&!ended.every(Boolean);t++){
              const r=await s.run({fields,token:new ort.Tensor('int64',y,[N,1]),hidden:h,first:new ort.Tensor('float32',Float32Array.of(t===0?1:0),[1])});h=r.next_hidden;
              for(let i=0;i<N;i++){let k=0;for(let j=1;j<V;j++)if(r.logits.data[i*V+j]>r.logits.data[i*V+k])k=j;y[i]=BigInt(k);if(!ended[i]){if(k===2)ended[i]=true;else words[i].push(f.vocab[k]);}}
            }
            const got=words.map(x=>x.join(' '));let assembled=got,expected=f.expected,python=f.python;
            if(name==='explain'){let i=0;assembled=f.counts.map(n=>{const v=got.slice(i,i+n).join(' ');i+=n;return v;});expected=f.assembled_expected;python=f.assembled_python;}
            out[name]={total:assembled.length,faithful:assembled.filter((x,i)=>x===expected[i]).length,python_parity:assembled.filter((x,i)=>x===python[i]).length,ended:ended.every(Boolean),example:assembled[0]};
            await s.release();
          }return out;
        }""")
        print(json.dumps(dict(protocol='genesis-browser-voice-v100',**result,authority=False,caveat='Actual browser-generated word sequences, held legacy combinations and all finite explanation combinations; fixture only, no owner authentication or unified live dialogue.')),flush=True)
        assert not errors and not external,(errors,external)
        assert all(r['ended'] and r['faithful']==r['python_parity']==r['total'] for r in result.values()),result
        b.close()
finally:server.shutdown();server.server_close()
