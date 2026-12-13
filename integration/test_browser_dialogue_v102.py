"""Owner-only HTTP fixture with real Chromium ONNX dialogue. Not Supabase or live hosting."""
import pathlib,sys,json,threading,secrets,hashlib,functools,mimetypes
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from http.cookies import SimpleCookie
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
root=pathlib.Path(sys.argv[1]).resolve()
snapshots=[json.loads(l) for l in open(sys.argv[2])]
def snap(body):
    raw=json.dumps(body,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
    return dict(body=body,digest=hashlib.sha256(raw).hexdigest())
legacy=snap(dict(id='legacy-fixture',revision=1,kind='legacy',data=[0,3,1]))
cases=[snapshots[0],snapshots[1],legacy]
(root/'snapshots.json').write_text(json.dumps(cases))
(root/'index.html').write_text('<!doctype html><meta charset="utf-8"><script src="/ort.min.js"></script>')
token=secrets.token_hex(32);state={'active':True,'revoke_after':None};lock=threading.Lock()
private={'manifest.json','explicit.onnx','context.onnx','voice.onnx','explain.onnx','snapshots.json','address.onnx','semantic.onnx','semantic.json','direction.onnx','direction.json'}
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(root),**kwargs)
    def authorized(self):
        c=SimpleCookie()
        try:c.load(self.headers.get('Cookie',''))
        except Exception:return False
        with lock:
            if not state['active'] or 'fixture_session' not in c or not secrets.compare_digest(c['fixture_session'].value,token):return False
            return True
    def reply(self,code,body=b'',typ='text/plain'):
        self.send_response(code);self.send_header('Content-Type',typ);self.send_header('Cache-Control','private, no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/auth':
            with lock:
                if state['revoke_after'] is not None:
                    if state['revoke_after']==0:state['active']=False;state['revoke_after']=None
                    else:state['revoke_after']-=1
            return self.reply(200 if self.authorized() else 403)
        if path.startswith('/private/'):
            name=path.removeprefix('/private/')
            if name not in private or not self.authorized():return self.reply(403)
            return self.reply(200,(root/name).read_bytes(),mimetypes.guess_type(name)[0] or 'application/octet-stream')
        if path not in ('/','/index.html','/browser_dialogue_v104.mjs','/extended_dialogue_v92.mjs','/learned_dialogue_v97.mjs','/directional_dialogue_v102.mjs','/directional_parser_v101.mjs','/address-fixture.json','/ort.min.js') and not (path.startswith('/ort-wasm') and '/' not in path[1:] and path.endswith(('.mjs','.wasm','.js'))):return self.reply(403)
        return super().do_GET()
    def do_HEAD(self):return self.reply(405)
    def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
base=f'http://127.0.0.1:{server.server_port}'
try:
    with sync_playwright() as p:
        b=p.chromium.launch();ctx=b.new_context();page=ctx.new_page();external=[];errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        def guard(r):
            if r.request.url.startswith(base+'/'):r.continue_()
            else:external.append(r.request.url);r.abort()
        page.route('**/*',guard);page.goto(base)
        assert page.request.get(base+'/private/voice.onnx').status==403
        assert page.request.get(base+'/voice.onnx').status==403
        ctx.add_cookies([dict(name='fixture_session',value='nonowner',url=base,httpOnly=True,sameSite='Strict')])
        assert page.request.get(base+'/private/manifest.json').status==403
        ctx.add_cookies([dict(name='fixture_session',value=token,url=base,httpOnly=True,sameSite='Strict')])
        assert page.request.get(base+'/private/voice.onnx').status==200
        got=page.evaluate("""async()=>{
          ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='/';
          const {createDialogue}=await import('/browser_dialogue_v104.mjs');
          const auth=async()=> (await fetch('/auth',{cache:'no-store'})).ok;
          const load=async name=>{const r=await fetch('/private/'+name,{cache:'no-store'});if(!r.ok)throw Error('asset');return new Uint8Array(await r.arrayBuffer());};
          const response=await fetch('/private/snapshots.json',{cache:'no-store'});if(!response.ok)throw Error('snapshot');
          const cases=await response.json();window.fixtureCases=cases;window.dialogue=await createDialogue(ort,load,auth);
          const [a,b,c]=cases,out=[];
          for(const [s,q,ret] of [[a,'repeat it please'],[a,'what is the assessment'],[a,'why is that'],[a,'repeat the previous response'],[a,'repeat the third most recent answer'],[a,'send the third most recent answer'],[a,'repeat it please'],[b,'what is the assessment'],[b,'what is the assessment',a.digest],[c,'what is the assessment'],[c,'which reports are disputed'],[c,'repeat that'],[c,'what should be checked next'],[c,'summarize everything']]){
            const r=await dialogue.ask(s,ret||s.digest,q);out.push({q,...r});
          }return out;
        }""")
        for i in (0,5,6,8):assert got[i]['answer'] is None,(i,got[i])
        for i,intent in ((1,0),(2,5),(3,0),(4,0),(7,0),(9,0),(10,1),(11,1),(12,2),(13,3)):
            assert got[i]['answer'] and got[i]['intent']==intent,(i,got[i])
        assert got[9]['answer']=='The claim is provisionally supported .'
        assert got[10]['answer']=='Disputed reports : first and second .'
        assert got[11]['answer']==got[10]['answer']
        assert all(x['authority'] is False for x in got)
        # Distinct historical intents make positional-reference errors observable.
        positional=page.evaluate("""async()=>{
          dialogue.clear();const s=fixtureCases[2],out=[];
          for(const q of ['what is the assessment','which reports are disputed','what should be checked next','say your oldest response once more','repeat your previous answer once again','say your earlier response once more','please forward your earlier response','repeat that']){
             out.push(await dialogue.ask(s,s.digest,q));
          }return out;
        }""")
        assert [x.get('intent') for x in positional[:6]]==[0,1,2,0,2,0],positional
        assert positional[6]['answer'] is None and positional[7]['answer'] is None,positional
        assert all(x['authority'] is False for x in positional)
        print(json.dumps(dict(protocol='integration-browser-v90-position',correct=8,total=8,authority=False,examples=positional,caveat='Real Chromium WASM; local owner HTTP fixture, not live Supabase.')),flush=True)
        extended=page.evaluate("""async()=>{
          const {createDialogue}=await import('/browser_dialogue_v104.mjs');
          const {extendedDialogue,neuralAddress,addressFeatures}=await import('/extended_dialogue_v92.mjs');
          const auth=async()=> (await fetch('/auth',{cache:'no-store'})).ok;
          const load=async name=>{const r=await fetch('/private/'+name,{cache:'no-store'});if(!r.ok)throw Error('asset');return new Uint8Array(await r.arrayBuffer());};
          const session=await ort.InferenceSession.create(await load('address.onnx'),{executionProviders:['wasm']});
          const rows=await (await fetch('/address-fixture.json')).json();
          let parity=0;for(const r of rows){if(JSON.stringify(addressFeatures(r.q))===JSON.stringify(r.features)&&await neuralAddress(ort,session,r.q)===r.address)parity++;}
          const inner=await createDialogue(ort,load,auth),d=extendedDialogue(inner,ort,session,auth),s=fixtureCases[2],out=[];
          const qs=['what is the assessment','which reports are disputed','what should be checked next','summarize everything','which reports are disputed','what is the assessment','what should be checked next','summarize everything'];
          for(const q of qs)out.push(await d.ask(s,s.digest,q));
          const oldest=await d.ask(s,s.digest,'say the eighth most recent answer again');
          const sixth=await d.ask(s,s.digest,'repeat answer number 6 from the end');
          const cross=await d.ask(fixtureCases[0],fixtureCases[0].digest,'say the eighth most recent answer again');
          await d.close();
          return {parity,total:rows.length,out,oldest,sixth,cross};
        }""")
        assert extended['parity']==extended['total']==72,extended
        assert all(x['answer'] for x in extended['out']),extended
        assert extended['oldest']==extended['out'][0],extended
        assert extended['sixth']==extended['out'][3],extended
        assert extended['cross']['answer'] is None,extended
        print(json.dumps(dict(protocol='integration-browser-v92-eight',**extended,authority=False,caveat='Actual Chromium WASM neural address and retained generated answers, local owner fixture.')),flush=True)
        learned=page.evaluate("""async()=>{
          const {createDialogue}=await import('/browser_dialogue_v104.mjs');
          const {learnedDialogue}=await import('/learned_dialogue_v97.mjs');
          const auth=async()=> (await fetch('/auth',{cache:'no-store'})).ok;
          const load=async n=>{const r=await fetch('/private/'+n,{cache:'no-store'});if(!r.ok)throw Error();return new Uint8Array(await r.arrayBuffer());};
          const {vocab}=JSON.parse(new TextDecoder().decode(await load('semantic.json')));
          const model=await ort.InferenceSession.create(await load('semantic.onnx'),{executionProviders:['wasm']});
          const d=learnedDialogue(await createDialogue(ort,load,auth),ort,model,vocab,auth),s=fixtureCases[2],out=[];
          for(const q of ['what is the assessment','which reports are disputed','what should be checked next','summarize everything','which reports are disputed','what is the assessment','what should be checked next','summarize everything'])out.push(await d.ask(s,s.digest,q));
          const oldest=await d.ask(s,s.digest,'please recall the eighth most recent response');
          const sixth=await d.ask(s,s.digest,'quote answer number 6 from the end again');
          const cross=await d.ask(fixtureCases[0],fixtureCases[0].digest,'recall the first most recent response');
          const a=await d.ask(fixtureCases[0],fixtureCases[0].digest,'what is the assessment');
          const explain=await d.ask(fixtureCases[0],fixtureCases[0].digest,'please clarify the first most recent response');
          const denied=await d.ask(fixtureCases[0],fixtureCases[0].digest,'send the first most recent response');
          await d.close();return {out,oldest,sixth,cross,a,explain,denied};
        }""")
        assert all(x['answer'] for x in learned['out']),learned
        assert learned['oldest']==learned['out'][0] and learned['sixth']==learned['out'][3],learned
        assert learned['cross']['answer'] is None and learned['denied']['answer'] is None,learned
        assert learned['a']['answer'] and learned['explain']['answer']==learned['a']['answer'],learned
        print(json.dumps(dict(protocol='integration-learned-v97',recall=2,grounded_explanation=1,denied=2,authority=False,examples=learned)),flush=True)
        directional=page.evaluate("""async()=>{
          const {createDialogue}=await import('/browser_dialogue_v104.mjs');
          const {directionalDialogue}=await import('/directional_dialogue_v102.mjs');
          const auth=async()=> (await fetch('/auth',{cache:'no-store'})).ok;
          const load=async n=>{const r=await fetch('/private/'+n,{cache:'no-store'});if(!r.ok)throw Error();return new Uint8Array(await r.arrayBuffer());};
          const {vocab}=JSON.parse(new TextDecoder().decode(await load('direction.json')));
          const model=await ort.InferenceSession.create(await load('direction.onnx'),{executionProviders:['wasm']});
          const d=directionalDialogue(await createDialogue(ort,load,auth),ort,model,vocab,auth),s=fixtureCases[2],out=[];
          for(const q of ['what is the assessment','which reports are disputed','what should be checked next','summarize everything'])out.push(await d.ask(s,s.digest,q));
          const oldest=await d.ask(s,s.digest,'repeat answer number 1 from the start');
          const newest=await d.ask(s,s.digest,'quote response number 1 from the end');
          const third=await d.ask(s,s.digest,'recall answer number 3 from the beginning');
          const cross=await d.ask(fixtureCases[0],fixtureCases[0].digest,'repeat answer number 1 from the start');
          await d.close();return {out,oldest,newest,third,cross};
        }""")
        assert all(x['answer'] for x in directional['out']),directional
        assert directional['oldest']==directional['out'][0] and directional['newest']==directional['oldest'] and directional['third']==directional['out'][2],directional
        assert directional['cross']['answer'] is None,directional
        print(json.dumps(dict(protocol='integration-direction-dialogue-v102',recall=3,cross_denied=True,authority=False,examples=directional)),flush=True)
        # Revocation during inference: allow first auth, reject final authorization.
        with lock:state['revoke_after']=1
        revoked=page.evaluate("async()=>dialogue.ask(fixtureCases[2],fixtureCases[2].digest,'what is the assessment')")
        assert revoked['answer'] is None
        assert page.request.get(base+'/private/voice.onnx').status==403
        page.evaluate("async()=>dialogue.close()")
        assert not errors and not external,(errors,external)
        print(json.dumps(dict(protocol='integration-browser-v90',interactions=len(got),answered=sum(x['answer'] is not None for x in got),withheld=sum(x['answer'] is None for x in got),unauthorized_asset_denials=3,revoked_asset_denial=1,revoked_answer_denial=1,examples=got,authority=False,caveat='Actual Chromium WASM with local HTTP session-cookie fixture, not live Supabase or owner authentication. Trusted server supplies snapshots. No remote model.' )),flush=True)
        b.close()
finally:server.shutdown();server.server_close()
