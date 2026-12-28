import test from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {privateModelLoader} from './private_model_loader_v3.mjs';
const owner='11111111-1111-4111-8111-111111111111',data=new Uint8Array([1,2,3]),meta={bytes:3,sha256:createHash('sha256').update(data).digest('hex')};
function fixture(make){
 const user={id:owner,email_confirmed_at:'fixture'},client={auth:{getUser:async()=>({data:{user}}),getSession:async()=>({data:{session:{user,access_token:'fixture'}}})}};
 let loader;loader=privateModelLoader({client,projectUrl:'https://example.invalid',publishableKey:'sb_publishable_fixture',ownerId:owner,fetchImpl:async()=>make(loader)});return loader;
}
const load=l=>l.download('v1/genesis.onnx',meta);
test('intact bytes',async()=>assert.deepEqual(await load(fixture(()=>new Response(data))),data));
test('truncated stream',async()=>assert.rejects(load(fixture(()=>new Response(new Uint8Array([1,2])))),/Integrity/));
test('oversized stream',async()=>assert.rejects(load(fixture(()=>new Response(new Uint8Array([1,2,3,4])))),/size/));
test('no body',async()=>assert.rejects(load(fixture(()=>new Response(null))),/Missing/));
test('invalid header cancels stream',async()=>{let canceled=false;const s=new ReadableStream({cancel(){canceled=true;}});await assert.rejects(load(fixture(()=>new Response(s,{headers:{'Content-Length':'4'}}))),/size/);assert.equal(canceled,true);});
test('session invalidation midstream blocks bytes',async()=>{const l=fixture(loader=>new Response(new ReadableStream({start(c){c.enqueue(data);},pull(c){loader.invalidate();c.close();}})));await assert.rejects(load(l));});
