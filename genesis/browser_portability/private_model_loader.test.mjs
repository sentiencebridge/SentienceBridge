import test from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {privateModelLoader} from './private_model_loader.mjs';
const owner='11111111-1111-4111-8111-111111111111',other='22222222-2222-4222-8222-222222222222';
const asset=new Uint8Array([1,2,3]),meta={bytes:3,sha256:createHash('sha256').update(asset).digest('hex')};
function fixture(id=owner,{status=200,body=asset,verified=true,onFetch=()=>{}}={}){
 const user={id,email_confirmed_at:verified?'confirmed':null};let calls=0;
 const client={auth:{getSession:async()=>({data:{session:{user,access_token:'fake-token'}}}),getUser:async()=>({data:{user}})}};
 const loader=privateModelLoader({client,projectUrl:'https://example.invalid',publishableKey:'sb_publishable_fixture',ownerId:owner,fetchImpl:async(url,opts)=>{calls++;assert.equal(url.pathname,'/storage/v1/object/authenticated/genesis-private-models/v1/genesis.onnx');assert.equal(opts.cache,'no-store');assert.equal(opts.redirect,'error');assert.equal(opts.headers.Authorization,'Bearer fake-token');onFetch(loader);return new Response(body,{status});}});
 return {loader,calls:()=>calls};
}
test('owner download and exact digest',async()=>{const f=fixture();assert.deepEqual(await f.loader.download('v1/genesis.onnx',meta),asset);});
test('wrong user and unverified owner denied before fetch',async()=>{for(const f of [fixture(other),fixture(owner,{verified:false})]){await assert.rejects(f.loader.download('v1/genesis.onnx',meta));assert.equal(f.calls(),0);}});
test('server denial and altered bytes fail closed',async()=>{for(const f of [fixture(owner,{status:403}),fixture(owner,{body:new Uint8Array([1,2,4])})])await assert.rejects(f.loader.download('v1/genesis.onnx',meta));});
test('unapproved path and size rejected',async()=>{const f=fixture();await assert.rejects(f.loader.download('../v1/genesis.onnx',meta));await assert.rejects(f.loader.download('v1/genesis.onnx',{...meta,bytes:1e9}));assert.equal(f.calls(),0);});
test('signout invalidates in-flight download',async()=>{const f=fixture(owner,{onFetch:l=>l.invalidate()});await assert.rejects(f.loader.download('v1/genesis.onnx',meta));});
