"""Loopback-only local neural demonstration. Never expose this server publicly."""
import secrets,json,importlib.util,pathlib,time,os
from http.server import HTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
ROOT=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('core',ROOT/'core-prototype-v1.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
core=mod.Core()
from core_relation_v13 import train,features,relation_model
import torch
relation_path=ROOT/'relation-v13.pt'
if relation_path.exists():
 relation=relation_model();relation.load_state_dict(torch.load(relation_path,weights_only=True));relation.eval()
else:relation=train(core,relation_path)
from core_relation_v14 import Triple,train_triple
triple_path=ROOT/'relation-v14.pt'
if triple_path.exists():
 triple=Triple();triple.load_state_dict(torch.load(triple_path,weights_only=True));triple.eval()
else:triple=train_triple(core,triple_path)
token=secrets.token_urlsafe(32)
sessions={}
# Test-only shorter TTL via explicitly launched loopback process; default 900 seconds.
TTL=int(os.environ.get('CORE_SESSION_TTL','900'));assert 1<=TTL<=900
HOST='127.0.0.1:8766';ORIGIN='http://'+HOST
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,status,body,kind='application/json'):
  data=body.encode();self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'");self.end_headers();self.wfile.write(data)
 def do_GET(self):
  if self.headers.get('Host')!=HOST:return self.send(403,'{}')
  if self.path=='/':return self.send(200,(ROOT/'core-ui-v14.html').read_text().replace('SESSION_TOKEN',token),'text/html; charset=utf-8')
  if self.path=='/ui.js':return self.send(200,(ROOT/'core-ui-v14.js').read_text(),'text/javascript; charset=utf-8')
  self.send(404,'{}')
 def do_POST(self):
  values=self.headers.get_all('X-Local-Token',[])
  if self.path!='/infer' or self.headers.get_all('Host',[])!=[HOST] or self.headers.get_all('Origin',[])!=[ORIGIN] or len(values)!=1 or not values[0].isascii() or not secrets.compare_digest(values[0],token):return self.send(403,'{}')
  if self.headers.get_content_type()!='application/json' or len(self.headers.get_all('Content-Type',[]))!=1 or self.headers.get('Transfer-Encoding') is not None or len(self.headers.get_all('Content-Length',[]))!=1:return self.send(400,json.dumps({'error':'Invalid bounded request'}))
  try:
   n=int(self.headers.get('Content-Length','0'))
   if not 0<n<=4096:raise ValueError('request size')
   self.connection.settimeout(3)
   def unique_pairs(pairs):
    result={}
    for key,value in pairs:
     if key in result:raise ValueError('duplicate key')
     result[key]=value
    return result
   def reject_constant(_):raise ValueError('non-finite JSON')
   r=json.loads(self.rfile.read(n),object_pairs_hook=unique_pairs,parse_constant=reject_constant)
   if isinstance(r,dict) and r.get('operation')=='conversation':
    if set(r)!={'operation','prompt','initial','updates'}:raise ValueError('conversation fields')
    result={'language':mod.dispatch(core,{'operation':'genesis','prompt':r['prompt']}),'memory':mod.dispatch(core,{'operation':'eden','initial':r['initial'],'updates':r['updates']}),'scope':'parallel frozen inference; no persistent state or memory-conditioned language'}
   elif isinstance(r,dict) and r.get('operation')=='memory_conversation':
    if set(r)!={'operation','subject','initial','updates'} or r['subject'] not in ('alder','birch'):raise ValueError('bounded memory query')
    mem=core.memory(r['initial'],r['updates'])
    places=('grove','river','tower');subject=r['subject'];initial=places[mem['initial_prediction']];current=places[mem['current_prediction']]
    prompt=f'{subject} was at the {initial}. update: {subject} is at the {current}. where is {subject} now?'
    result={'language':core.language(prompt),'memory':mem,'scope':'recall-conditioned evidence prefix; synthetic domain; no persistent state'}
   elif isinstance(r,dict) and r.get('operation')=='memory_dialogue':
    if set(r)!={'operation','subject','initial','turns'} or r['subject'] not in ('alder','birch') or not isinstance(r['turns'],list) or not 1<=len(r['turns'])<=16:raise ValueError('bounded dialogue')
    subject=r['subject'];places=('grove','river','tower');updates=[];answers=[]
    for turn in r['turns']:
     if not isinstance(turn,dict):raise ValueError('turn')
     if set(turn)=={'update'}:
      updates.append(turn['update']);core.memory(r['initial'],updates)
     elif turn=={'ask':'current'}:
      mem=core.memory(r['initial'],updates)
      prompt=f"{subject} was at the {places[mem['initial_prediction']]}. update: {subject} is at the {places[mem['current_prediction']]}. where is {subject} now?"
      answers.append({'memory':mem,'language':core.language(prompt)})
     else:raise ValueError('turn')
    result={'answers':answers,'scope':'bounded replayed neural memory dialogue; no cross-request persistence'}
   elif isinstance(r,dict) and r.get('operation') in ('session_open','session_turn','session_close'):
    now=time.monotonic()
    for key in list(sessions):
     if now-sessions[key]['created']>=TTL:del sessions[key]
    op=r['operation']
    if op=='session_open':
     if set(r)!={'operation','subject','initial'} or r['subject'] not in ('alder','birch') or len(sessions)>=32:raise ValueError('session')
     core.memory(r['initial'],[])
     sid=secrets.token_urlsafe(32);sessions[sid]={'subject':r['subject'],'initial':r['initial'],'updates':[],'created':now}
     result={'session':sid}
    else:
     sid=r.get('session')
     if not isinstance(sid,str) or sid not in sessions or 'entities' in sessions[sid]:raise ValueError('session')
     state=sessions[sid]
     if op=='session_close':
      if set(r)!={'operation','session'}:raise ValueError('fields')
      del sessions[sid];result={'closed':True}
     else:
      if set(r)!={'operation','session','turn'}:raise ValueError('fields')
      turn=r['turn'];subject=state['subject'];places=('grove','river','tower')
      if isinstance(turn,dict) and set(turn)=={'update'} and len(state['updates'])<128:
       updates=state['updates']+[turn['update']];core.memory(state['initial'],updates);state['updates']=updates;result={'updated':True}
      elif turn=={'ask':'current'}:
       mem=core.memory(state['initial'],state['updates'])
       prompt=f"{subject} was at the {places[mem['initial_prediction']]}. update: {subject} is at the {places[mem['current_prediction']]}. where is {subject} now?"
       result={'memory':mem,'language':core.language(prompt)}
      else:raise ValueError('turn')
   elif isinstance(r,dict) and r.get('operation') in ('multi_open','multi_turn','multi_close'):
    now=time.monotonic()
    for key in list(sessions):
     if now-sessions[key]['created']>=TTL:del sessions[key]
    op=r['operation']
    if op=='multi_open':
     if set(r)!={'operation','initials'} or not isinstance(r['initials'],dict) or not 1<=len(r['initials'])<=2 or not set(r['initials'])<={'alder','birch'} or len(sessions)>=32:raise ValueError('session')
     for initial in r['initials'].values():core.memory(initial,[])
     sid=secrets.token_urlsafe(32);sessions[sid]={'entities':{k:{'initial':v,'updates':[]} for k,v in r['initials'].items()},'created':now}
     result={'session':sid}
    else:
     sid=r.get('session')
     if not isinstance(sid,str) or sid not in sessions or 'entities' not in sessions[sid]:raise ValueError('session')
     if op=='multi_close':
      if set(r)!={'operation','session'}:raise ValueError('fields')
      del sessions[sid];result={'closed':True}
     else:
      if set(r)!={'operation','session','subject','turn'} or r['subject'] not in sessions[sid]['entities']:raise ValueError('subject')
      subject=r['subject'];state=sessions[sid]['entities'][subject];turn=r['turn'];places=('grove','river','tower')
      if isinstance(turn,dict) and set(turn)=={'update'} and len(state['updates'])<128:
       updates=state['updates']+[turn['update']];core.memory(state['initial'],updates);state['updates']=updates;result={'updated':True}
      elif turn=={'ask':'current'}:
       mem=core.memory(state['initial'],state['updates'])
       prompt=f"{subject} was at the {places[mem['initial_prediction']]}. update: {subject} is at the {places[mem['current_prediction']]}. where is {subject} now?"
       result={'memory':mem,'language':core.language(prompt)}
      else:raise ValueError('turn')
   elif isinstance(r,dict) and r.get('operation')=='joint_recall':
    if set(r)!={'operation','session'}:raise ValueError('fields')
    now=time.monotonic()
    for key in list(sessions):
     if now-sessions[key]['created']>=TTL:del sessions[key]
    state=sessions.get(r['session'])
    if not state or set(state.get('entities',{}))!={'alder','birch'}:raise ValueError('session')
    places=('grove','river','tower')
    a,b=(core.memory(state['entities'][k]['initial'],state['entities'][k]['updates']) for k in ('alder','birch'))
    ctx=f"alder was at the {places[a['initial_prediction']]}. birch is at the {places[b['current_prediction']]}. update: alder is at the {places[a['current_prediction']]}."
    result={'memory':{'alder':a,'birch':b},'answers':{k:core.language(ctx+' where is '+k+' now?') for k in ('alder','birch')},'scope':'joint neural recall via bounded evidence prefix, not latent fusion'}
   elif isinstance(r,dict) and r.get('operation')=='compare_recall':
    if set(r)!={'operation','session'} or not isinstance(r['session'],str):raise ValueError('fields')
    now=time.monotonic()
    for key in list(sessions):
     if now-sessions[key]['created']>=TTL:del sessions[key]
    state=sessions.get(r['session'])
    if not state or set(state.get('entities',{}))!={'alder','birch'}:raise ValueError('session')
    places=('grove','river','tower')
    a,b=(core.memory(state['entities'][k]['initial'],state['entities'][k]['updates']) for k in ('alder','birch'))
    ctx=f"alder was at the {places[a['initial_prediction']]}. birch is at the {places[b['current_prediction']]}. update: alder is at the {places[a['current_prediction']]}."
    result={'memory':{'alder':a,'birch':b},'answers':{k:core.language(ctx+' where is '+k+' now?') for k in ('alder','birch')},'same_location':a['current_prediction']==b['current_prediction'],'learned_same_location':bool(relation(torch.cat([features(core,state['entities'][k]['initial'],state['entities'][k]['updates']) for k in ('alder','birch')])).argmax().item()),'scope':'learned classifier on frozen neural memory reader probabilities; deterministic comparison retained as reference'}
   elif isinstance(r,dict) and r.get('operation')=='triple_relation':
    if set(r)!={'operation','histories'} or not isinstance(r['histories'],list) or len(r['histories'])!=3:raise ValueError('histories')
    rows=[];recalls=[]
    for entry in r['histories']:
     if not isinstance(entry,dict) or set(entry)!={'initial','updates'}:raise ValueError('entry')
     recalls.append(core.memory(entry['initial'],entry['updates'])['current_prediction']);rows.append(features(core,entry['initial'],entry['updates']))
    with torch.no_grad():scores=triple(torch.stack(rows)[None]).softmax(1)[0]
    result={'learned_distinct_locations':int(scores.argmax())+1,'recalls':recalls,'probabilities':scores.tolist(),'scope':'synthetic three-entity relation; probabilities uncalibrated'}
   else:result=mod.dispatch(core,r)
   self.send(200,json.dumps(result))
  except (ValueError,TypeError,KeyError,TimeoutError):self.send(400,json.dumps({'error':'Invalid bounded request'}))
if __name__=='__main__':
 print('Local neural prototype: '+ORIGIN,flush=True);HTTPServer(('127.0.0.1',8766),Handler).serve_forever()
