import {test} from 'node:test';import assert from 'node:assert/strict';import {randomUUID,randomBytes} from 'node:crypto';import {mkdtemp,mkdir,readFile,rm} from 'node:fs/promises';import {join} from 'node:path';import {tmpdir} from 'node:os';import {chromium} from 'playwright';
import {createServer} from 'node:http';import {spawn} from 'node:child_process';import {once} from 'node:events';import {packRelease} from './private_release_v107.mjs';
const base=process.env.API_URL,anon=process.env.ANON_KEY,admin=process.env.SERVICE_ROLE_KEY;
if(!base||!['127.0.0.1','localhost'].includes(new URL(base).hostname)||!anon||!admin)throw Error('Local stack required');
const endpoint='http://127.0.0.1:8789/function';
async function api(path,key,token,body,method='POST',type='application/json'){return fetch(base+path,{method,headers:{apikey:key,Authorization:'Bearer '+token,'Content-Type':type},...(body===undefined?{}:{body:type==='application/json'?JSON.stringify(body):body})});}
async function user(){const email=randomUUID()+'@example.test',password=randomBytes(24).toString('hex');const r=await api('/auth/v1/admin/users',admin,admin,{email,password,email_confirm:true});assert.ok(r.ok);const u=await r.json();const s=await api('/auth/v1/token?grant_type=password',anon,anon,{email,password});assert.ok(s.ok);return {id:u.id,token:(await s.json()).access_token};}
test('real local Supabase tokens and storage + real Chromium neural conversation',async()=>{
 const owner=await user(),other=await user();
 assert.ok((await api('/storage/v1/bucket',admin,admin,{id:'genesis-prototype',name:'genesis-prototype',public:false})).ok);
 assert.ok((await api('/rest/v1/rpc/prototype_test_set_owner',admin,admin,{owner_id:owner.id})).ok);
 const root=await mkdtemp(join(tmpdir(),'private-e2e-'));let browser,server,edge;
 try{
  const snapshot=JSON.parse((await readFile(process.env.SNAPSHOT_FILE,'utf8')).split('\n')[0]);
  const p=await packRelease({modelDir:process.env.MODEL_DIR,snapshot,retained:snapshot.digest,outDir:root});
  for(const n of ['manifest.json','explicit.onnx','context.onnx','voice.onnx','explain.onnx','snapshot.json','direction.onnx','direction.json','uncertainty.onnx','uncertainty.json']){
   const b=await readFile(join(root,p.release,n));assert.ok((await api('/storage/v1/object/genesis-prototype/'+p.release+'/'+n,admin,admin,b,'POST','application/octet-stream')).ok);
  }
  const userCheck=async token=>{const r=await api('/auth/v1/user',anon,token,undefined,'GET');if(!r.ok)return null;const u=await r.json();const s=await api('/rest/v1/rpc/prototype_session_active',anon,token,{});return s.ok&&await s.json()===true?u:null;};
  const readPrivate=async(token,path)=>{const r=await api('/storage/v1/object/authenticated/genesis-prototype/'+path,anon,token,undefined,'GET');if(!r.ok)throw Error('private');return new Uint8Array(await r.arrayBuffer());};
  server=createServer(async(req,res)=>{
   const path=new URL(req.url,'http://127.0.0.1').pathname;
   res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');
   if(path==='/'){res.setHeader('Content-Type','text/html');return res.end('<!doctype html><script src="/ort.min.js"></script>');}
   const n=path.slice(1);let file;
   if(['prototype_browser_v107.mjs','directional_dialogue_v106.mjs','directional_parser_v101.mjs','anchor_comparison_v107.mjs'].includes(n))file=join(process.cwd(),'integration',n);
   else if(n==='browser_dialogue_v104.mjs')file=join(process.env.VOICE_DIR,n);
   else if(/^ort[\w.-]+\.(js|mjs|wasm)$/.test(n))file=join(process.cwd(),'node_modules/onnxruntime-web/dist',n);
   else {res.statusCode=404;return res.end();}
   try{res.setHeader('Content-Type',n.endsWith('.wasm')?'application/wasm':'text/javascript');return res.end(await readFile(file));}catch{res.statusCode=404;return res.end();}
  });server.listen(0,'127.0.0.1');await once(server,'listening');const origin='http://127.0.0.1:'+server.address().port;
  edge=spawn('deno',['run','--allow-env=SUPABASE_URL,SUPABASE_ANON_KEY,GENESIS_PROTOTYPE_OWNER_ID,GENESIS_PROTOTYPE_ORIGIN,GENESIS_LOCAL_ONLY','--allow-net=127.0.0.1','integration/prototype_edge_v107.ts'],{env:{...process.env,SUPABASE_URL:base,SUPABASE_ANON_KEY:anon,GENESIS_PROTOTYPE_OWNER_ID:owner.id,GENESIS_PROTOTYPE_ORIGIN:origin,GENESIS_LOCAL_ONLY:'1'},stdio:['ignore','ignore','pipe']});
  let ready=false;for(let i=0;i<60;i++){try{const x=await fetch(endpoint,{method:'OPTIONS',headers:{Origin:origin}});if(x.status===204){ready=true;break;}}catch{}await new Promise(r=>setTimeout(r,250));}assert.ok(ready,'local Deno gateway did not start');
  browser=await chromium.launch();const page=await browser.newPage();const errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.route('**/*',route=>{const u=new URL(route.request().url());return [origin,'http://127.0.0.1:8789'].includes(u.origin)?route.continue():route.abort();});
  await page.goto(origin);
  const init=async token=>page.evaluate(async ({token,anon,release,origin,endpoint})=>{
   ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=origin+'/';
   const {openPrototype}=await import('/prototype_browser_v107.mjs');const {createDialogue}=await import('/browser_dialogue_v104.mjs');
   window.currentToken=token;try{window.session=await openPrototype({endpoint,allowLoopback:true,release,publishableKey:anon,getToken:async()=>window.currentToken,createDialogue,ort});return true;}catch{return false;}
  },{token,anon,release:p.release,origin,endpoint});
  assert.equal(await init(other.token),false);assert.equal(await init(owner.token),true);
  const answer=await page.evaluate(()=>session.ask('what is the assessment'));assert.ok(answer.answer);assert.equal(answer.authority,false);assert.equal(answer.digest,snapshot.digest);
  const again=await page.evaluate(async()=>{const [a,b]=await Promise.all([session.ask('what is the assessment'),session.ask('what is the assessment')]);return [a,b];});assert.equal(again.filter(x=>x.answer).length,1);assert.ok(again.every(x=>x.authority===false));
  const check=async(token,body,requestOrigin=origin)=>fetch(endpoint,{method:'POST',headers:{Origin:requestOrigin,Authorization:'Bearer '+token,'Content-Type':'application/json'},body:JSON.stringify(body)});
  assert.equal((await check(anon,{op:'authorize'})).status,403);
  assert.equal((await check(owner.token,{op:'authorize'},'https://untrusted.example')).status,403);
  assert.equal((await check(owner.token,{op:'asset',release:p.release,name:'../voice.onnx'})).status,400);
  assert.equal((await check(owner.token,{op:'asset',release:'0'.repeat(64),name:'voice.onnx'})).status,404);
  const okAsset=await check(owner.token,{op:'asset',release:p.release,name:'voice.onnx'});assert.equal(okAsset.status,200);assert.match(okAsset.headers.get('cache-control'),/no-store/);await okAsset.arrayBuffer();
  const oldest=await page.evaluate(()=>session.ask('repeat answer number 1 from the start'));assert.equal(oldest.answer,answer.answer);
  const latest=await page.evaluate(()=>session.ask('quote response number 1 from the end'));assert.equal(latest.answer,oldest.answer);
  const follow=await page.evaluate(()=>session.ask('repeat that'));assert.equal(follow.answer,answer.answer);
  const compare=await page.evaluate(()=>session.ask('compare anchor one with anchor two'));const a=snapshot.body.data.anchors.slice(0,2);const expected=a.every(x=>x.available)?'anchor one is '+(a[0].value>a[1].value?'higher than':a[0].value<a[1].value?'lower than':'equal to')+' anchor two':a.every(x=>!x.available)?'cannot compare because both are missing':'cannot compare because anchor '+(!a[0].available?'one':'two')+' is missing';assert.equal(compare.answer,expected);assert.equal(compare.authority,false);
  const recall=await page.evaluate(()=>session.ask('repeat that'));assert.equal(recall.answer,compare.answer);
  const deniedDirect=await fetch(endpoint,{method:'POST',headers:{Origin:origin,Authorization:'Bearer '+other.token,'Content-Type':'application/json'},body:JSON.stringify({op:'authorize'})});assert.equal(deniedDirect.status,403);
  const large=await fetch(endpoint,{method:'POST',headers:{Origin:origin,Authorization:'Bearer '+owner.token,'Content-Type':'application/json'},body:'x'.repeat(513)});assert.equal(large.status,400);
  await page.evaluate(t=>window.currentToken=t,other.token);assert.equal((await page.evaluate(()=>session.ask('what is the assessment'))).answer,null);
  assert.equal(await init(owner.token),true);
  assert.ok((await api('/auth/v1/logout?scope=local',anon,owner.token,{})).ok);
  assert.equal((await page.evaluate(()=>session.ask('what is the assessment'))).answer,null);
  await assert.rejects(readPrivate(owner.token,p.release+'/voice.onnx'));
  assert.deepEqual(errors,[]);console.log(JSON.stringify({protocol:'private-browser-v107',owner:true,nonowner_denied:true,revoked:true,concurrent_denied:true,directional_recall:true,anchor_comparison:true,invalid_origin_denied:true,invalid_asset_denied:true,answer:answer.answer,authority:false,caveat:'Real local Supabase, Deno gateway and Chromium over loopback HTTP without response interception; synthetic cognitive engine output, not hosted owner account.'}));
 }finally{if(browser)await browser.close();if(edge)edge.kill();if(server)await new Promise(r=>server.close(r));await rm(root,{recursive:true,force:true});}
});