import test from 'node:test';
import assert from 'node:assert/strict';
import {prototypeGateway} from './prototype_gateway_v88.mjs';
const owner='11111111-1111-4111-8111-111111111111',origin='https://prototype.example',release='a'.repeat(64);
const verified={id:owner,email_confirmed_at:'2026-01-01'};
const input={op:'asset',release,name:'context.onnx'};
const req=(token,body=input,from=origin)=>new Request('https://example.test/function',{method:'POST',headers:{origin:from,...(token?{authorization:'Bearer '+token}:{}),'content-type':'application/json'},body:JSON.stringify(body)});
test('verified UUID and authenticated private read, no cache',async()=>{
 let reads=0;const gateway=prototypeGateway({ownerId:owner,origin,getUser:async t=>t==='owner'?verified:{...verified,id:'other'},readPrivate:async(t,p)=>{reads++;assert.equal(t,'owner');assert.equal(p,release+'/context.onnx');return new Uint8Array([1,2,3]);}});
 for(const token of [null,'other'])assert.equal((await gateway(req(token))).status,403);
 assert.equal((await gateway(req('owner',input,'https://evil.example'))).status,403);
 assert.equal((await gateway(req('owner',{...input,name:'../secret'}))).status,400);
 assert.equal(reads,0);
 const r=await gateway(req('owner'));assert.equal(r.status,200);assert.equal(r.headers.get('cache-control'),'private, no-store');assert.deepEqual([...new Uint8Array(await r.arrayBuffer())],[1,2,3]);
});
test('revocation during private read withholds bytes',async()=>{
 let active=true;
 const gateway=prototypeGateway({ownerId:owner,origin,getUser:async()=>active?verified:null,readPrivate:async()=>{active=false;return new Uint8Array([9]);}});
 assert.equal((await gateway(req('owner'))).status,403);
});
test('unconfirmed, anonymous and auth errors fail closed',async()=>{
 for(const getUser of [async()=>({...verified,email_confirmed_at:null}),async()=>({...verified,is_anonymous:true}),async()=>{throw Error('private detail');}]){
 const gateway=prototypeGateway({ownerId:owner,origin,getUser,readPrivate:async()=>{throw Error('must not read');}});
 const r=await gateway(req('owner'));assert.equal(r.status,403);assert.equal((await r.json()).error,'Unavailable');
 }
});
test('malformed and oversized assets rejected',async()=>{
 for(const bytes of [null,new Uint8Array(),new Uint8Array(16*1024*1024+1)]){
 const gateway=prototypeGateway({ownerId:owner,origin,getUser:async()=>verified,readPrivate:async()=>bytes});
 assert.equal((await gateway(req('owner'))).status,404);
 }
});
