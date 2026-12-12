import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {openPrototype} from './prototype_browser_v89.mjs';
const hash=b=>createHash('sha256').update(b).digest('hex'),enc=x=>new TextEncoder().encode(JSON.stringify(x));
function fixture(){
 const snap={body:{id:'test'},digest:'b'.repeat(64)},files={'snapshot.json':enc(snap)};
 for(const name of ['explicit','context','voice','explain'])files[name+'.onnx']=new Uint8Array([1,2,name.length]);
 const manifest={files:Object.fromEntries(Object.entries(files).map(([n,b])=>[n,hash(b)])),snapshotDigest:snap.digest};
 files['manifest.json']=enc(manifest);const release=hash(files['manifest.json']);
 const state={active:true,closed:0,tamper:null,revokeInAsk:false};
 return {state,params:{endpoint:'https://prototype.example/function',release,publishableKey:'publishable-fixture',getToken:async()=>state.active?'owner':null,
 fetcher:async(url,req)=>{assert.equal(req.headers.apikey,'publishable-fixture');const p=JSON.parse(req.body);if(!state.active)return new Response(null,{status:403});if(p.op==='authorize')return Response.json({authorized:true});assert.equal(p.release,release);return new Response(p.name===state.tamper?new Uint8Array([9]):files[p.name]);},
 createDialogue:async(ort,load,auth)=>{assert.equal(await auth(),true);for(const n of ['manifest.json','explicit.onnx','context.onnx','voice.onnx','explain.onnx'])assert.deepEqual(await load(n),files[n]);return {ask:async(s,d,q)=>{assert.equal(d,snap.digest);assert.deepEqual(s,snap);if(state.revokeInAsk)state.active=false;return {answer:q,authority:false};},close:async()=>{state.closed++;}};}}};
}
test('pinned release and model hashes validated before dialogue',async()=>{const {params,state}=fixture();const session=await openPrototype(params);assert.deepEqual(await session.ask('test'),{answer:'test',authority:false});await session.close();assert.equal(state.closed,1);assert.equal((await session.ask('later')).answer,null);});
test('altered manifest, model and snapshot rejected',async()=>{for(const name of ['manifest.json','context.onnx','snapshot.json']){const {params,state}=fixture();state.tamper=name;await assert.rejects(openPrototype(params),/Unavailable/);}});
test('revocation during answer closes dialogue and withholds output',async()=>{const {params,state}=fixture();const session=await openPrototype(params);state.revokeInAsk=true;assert.equal((await session.ask('test')).answer,null);assert.equal(state.closed,1);state.active=true;assert.equal((await session.ask('test')).answer,null);});
