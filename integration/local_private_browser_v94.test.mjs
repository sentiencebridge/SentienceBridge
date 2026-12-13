import {test} from 'node:test';import assert from 'node:assert/strict';import {randomUUID,randomBytes} from 'node:crypto';import {mkdtemp,mkdir,readFile,rm} from 'node:fs/promises';import {join} from 'node:path';import {tmpdir} from 'node:os';import {chromium} from 'playwright';
import {prototypeGateway} from './prototype_gateway_v88.mjs';import {packRelease} from './private_release_v93.mjs';
const base=process.env.API_URL,anon=process.env.ANON_KEY,admin=process.env.SERVICE_ROLE_KEY;
if(!base||!['127.0.0.1','localhost'].includes(new URL(base).hostname)||!anon||!admin)throw Error('Local stack required');
const origin='https://prototype.example';
async function api(path,key,token,body,method='POST',type='application/json'){return fetch(base+path,{method,headers:{apikey:key,Authorization:'Bearer '+token,'Content-Type':type},...(body===undefined?{}:{body:type==='application/json'?JSON.stringify(body):body})});}
async function user(){const email=randomUUID()+'@example.test',password=randomBytes(24).toString('hex');const r=await api('/auth/v1/admin/users',admin,admin,{email,password,email_confirm:true});assert.ok(r.ok);const u=await r.json();const s=await api('/auth/v1/token?grant_type=password',anon,anon,{email,password});assert.ok(s.ok);return {id:u.id,token:(await s.json()).access_token};}
test('real local Supabase tokens and storage + real Chromium neural conversation',async()=>{
 const owner=await user(),other=await user();
 assert.ok((await api('/storage/v1/bucket',admin,admin,{id:'genesis-prototype',name:'genesis-prototype',public:false})).ok);
 assert.ok((await api('/rest/v1/rpc/prototype_test_set_owner',admin,admin,{owner_id:owner.id})).ok);
 const root=await mkdtemp(join(tmpdir(),'private-e2e-'));let browser;
 try{
  const snapshot=JSON.parse((await readFile(process.env.SNAPSHOT_FILE,'utf8')).split('\n')[0]);
  const p=await packRelease({modelDir:process.env.MODEL_DIR,snapshot,retained:snapshot.digest,outDir:root});
  for(const n of ['manifest.json','explicit.onnx','context.onnx','voice.onnx','explain.onnx','snapshot.json']){
   const b=await readFile(join(root,p.release,n));assert.ok((await api('/storage/v1/object/genesis-prototype/'+p.release+'/'+n,admin,admin,b,'POST','application/octet-stream')).ok);
  }
  const userCheck=async token=>{const r=await api('/auth/v1/user',anon,token,undefined,'GET');if(!r.ok)return null;const u=await r.json();const s=await api('/rest/v1/rpc/prototype_session_active',anon,token,{});return s.ok&&await s.json()===true?u:null;};
  const readPrivate=async(token,path)=>{const r=await api('/storage/v1/object/authenticated/genesis-prototype/'+path,anon,token,undefined,'GET');if(!r.ok)throw Error('private');return new Uint8Array(await r.arrayBuffer());};
  const gateway=prototypeGateway({getUser:userCheck,readPrivate,ownerId:owner.id,origin});
  browser=await chromium.launch();const page=await browser.newPage();const errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.route('**/*',async route=>{
   const req=route.request(),url=new URL(req.url());if(url.origin!==origin)return route.abort();
   if(url.pathname==='/function'){
    const headers=await req.allHeaders();const body=req.postData();const r=await gateway(new Request(req.url(),{method:req.method(),headers,...(body?{body}:{})}));
    return route.fulfill({status:r.status,headers:Object.fromEntries(r.headers),body:Buffer.from(await r.arrayBuffer())});
   }
   if(url.pathname==='/')return route.fulfill({contentType:'text/html',body:'<!doctype html><script src="/ort.min.js"></script>'});
   let name=url.pathname.slice(1),file;
   if(name==='prototype_browser_v89.mjs')file=join(process.cwd(),'integration',name);
   else if(name==='browser_dialogue_v104.mjs')file=join(process.env.VOICE_DIR,name);
   else if(/^ort[\w.-]+\.(js|mjs|wasm)$/.test(name))file=join(process.cwd(),'node_modules/onnxruntime-web/dist',name);
   else return route.abort();
   try{return await route.fulfill({body:await readFile(file),contentType:name.endsWith('.wasm')?'application/wasm':'text/javascript'});}catch{return route.abort();}
  });
  await page.goto(origin);
  const init=async token=>page.evaluate(async ({token,anon,release,origin})=>{
   ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=origin+'/';
   const {openPrototype}=await import('/prototype_browser_v89.mjs');const {createDialogue}=await import('/browser_dialogue_v104.mjs');
   try{window.session=await openPrototype({endpoint:origin+'/function',release,publishableKey:anon,getToken:async()=>token,createDialogue,ort});return true;}catch{return false;}
  },{token,anon,release:p.release,origin});
  assert.equal(await init(other.token),false);assert.equal(await init(owner.token),true);
  const answer=await page.evaluate(()=>session.ask('what is the assessment'));assert.ok(answer.answer);assert.equal(answer.authority,false);assert.equal(answer.digest,snapshot.digest);
  const follow=await page.evaluate(()=>session.ask('repeat that'));assert.equal(follow.answer,answer.answer);
  assert.ok((await api('/auth/v1/logout?scope=local',anon,owner.token,{})).ok);
  assert.equal((await page.evaluate(()=>session.ask('what is the assessment'))).answer,null);
  await assert.rejects(readPrivate(owner.token,p.release+'/voice.onnx'));
  assert.deepEqual(errors,[]);console.log(JSON.stringify({protocol:'private-browser-v94',owner:true,nonowner_denied:true,revoked:true,answer:answer.answer,authority:false,caveat:'Real local Supabase and Chromium through intercepted gateway transport; synthetic cognitive engine output, not hosted owner account.'}));
 }finally{if(browser)await browser.close();await rm(root,{recursive:true,force:true});}
});