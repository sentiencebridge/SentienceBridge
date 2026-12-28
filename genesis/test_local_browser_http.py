"""Exercise the real neural checkpoint through a loopback HTTP request."""
import json,sys,threading,urllib.request,urllib.error
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from local_browser_server import make_server,MAX_BODY
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,t=load(next(root.rglob('control_contextual_query.pt')),next(root.rglob('tokenizer.json')))
    with make_server(m,t) as srv:
        thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{srv.server_port}'
        def request(path,body=None,headers=None):
            req=urllib.request.Request(base+path,data=body,headers=headers or {})
            try:
                with urllib.request.urlopen(req,timeout=30) as r:return r.status,r.read(),dict(r.headers)
            except urllib.error.HTTPError as e:return e.code,e.read(),dict(e.headers)
        def post(obj,headers=None):
            return request('/infer',json.dumps(obj).encode(),{'Content-Type':'application/json',**(headers or {})})
        try:
            code,html,h=request('/');assert code==200 and b'Genesis' in html and 'Content-Security-Policy' in h
            assert request('/app.js')[0]==200 and request('/style.css')[0]==200
            assert request('/not-found')[0]==404
            assert post({'context':'','question':'<end>'})[0]==400
            assert post({'context':'','question':'hello'},{'Origin':'https://example.com'})[0]==403
            assert post({'context':'','question':'hello'},{'Host':'example.com'})[0]==403
            assert post({'context':'','question':'hello'},{'Content-Type':'text/plain'})[0]==415
            assert post({'context':'x'*MAX_BODY,'question':'hello'})[0]==413
            rows=[]
            for ctx,q in [('My name is Tavi Nolu.','What is my name?'),('I enjoy reading ancient maps.','What do I enjoy doing?'),('Sulo owns a ball. Sulo gives the ball to Karo.','Who owns the ball now?'),('','What is the meaning of life?')]:
                code,data,_=post(dict(context=ctx,question=q));assert code==200
                r=json.loads(data);direct=generate(m,t,format_request(ctx,q));assert r['answer']==direct['answer'] and r['verified'] is False
                rows.append(dict(question=q,context=ctx,actual=r['answer'],tokens=r['generated_tokens']))
            report=dict(protocol='genesis-loopback-browser-v1',http_checks=13,actual_responses=rows,caveat='HTTP and asset checks with real frozen Genesis checkpoint; not a graphical browser test, semantic accuracy guarantee, authenticated remote service, or deployment. No persistence or external model.')
            print(json.dumps(report),flush=True);(out/'summary.json').write_text(json.dumps(report,indent=2))
        finally:srv.shutdown();thread.join()
if __name__=='__main__':main(*sys.argv[1:])
