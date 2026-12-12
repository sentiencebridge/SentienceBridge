"""Actual ONNX Runtime Web CPU inference, loopback only, fixture weights not persisted."""
import pathlib,sys,threading,functools,json
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from playwright.sync_api import sync_playwright
root=pathlib.Path(sys.argv[1]).resolve()
(root/'index.html').write_text('<!doctype html><meta charset="utf-8"><script src="ort.min.js"></script>')
server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(SimpleHTTPRequestHandler,directory=str(root)));threading.Thread(target=server.serve_forever,daemon=True).start()
base=f'http://127.0.0.1:{server.server_port}/'
try:
    with sync_playwright() as p:
        browser=p.chromium.launch();page=browser.new_page();errors=[];external=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        def guard(route):
            if route.request.url.startswith(base):route.continue_()
            else:external.append(route.request.url);route.abort()
        page.route('**/*',guard);page.goto(base)
        result=page.evaluate("""async()=>{
          ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='./';
          const f=await (await fetch('fixture.json')).json(),s=await ort.InferenceSession.create('context.onnx',{executionProviders:['wasm']});
          const words=q=>(q.toLowerCase().match(/[a-z]+/g)||[]).map(w=>({responses:'response',answers:'answer'}[w]||w));
          const flat=Float32Array.from(f.questions.flatMap(q=>f.vocab.map(w=>+words(q).includes(w))));
          const o=await s.run({features:new ort.Tensor('float32',flat,[f.questions.length,f.vocab.length])});
          let max=0,correct=0,total=0;
          for(let i=0;i<f.questions.length;i++){
            const q=f.questions[i],w=words(q),a=Array.from(o.logits.data.slice(i*5,i*5+5));a.forEach((v,j)=>max=Math.max(max,Math.abs(v-f.logits[i][j])));
            const k=a.indexOf(Math.max(...a)),prob=1/a.reduce((n,v)=>n+Math.exp(v-a[k]),0);
            for(let j=0;j<f.histories.length;j++){const [a,b,c]=f.histories[j];let r=4;if(w.length&&w.every(x=>f.vocab.includes(x))&&prob>=.8){r=(k===0?a:k===1&&[0,3,5].includes(a)?5:k===2?b:k===4?c:null)??4;}total++;correct+=+(r===f.expected[i][j]);}
          }
          await s.release();return {max_abs_error:max,correct,total,questions:f.questions.length};
        }""")
        assert result['max_abs_error']<1e-4 and result['correct']==result['total'] and not errors and not external,(result,errors,external)
        print(json.dumps(dict(protocol='context-browser-v99',**result,authority=False,caveat='Actual Chromium single-threaded WASM, local temporary fixture, classifier only; no authenticated production hosting.')))
        browser.close()
finally:server.shutdown();server.server_close()
