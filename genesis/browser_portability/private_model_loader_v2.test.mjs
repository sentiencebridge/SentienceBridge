import test from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';
import {privateModelLoader} from './private_model_loader_v2.mjs';
const owner='11111111-1111-4111-8111-111111111111',other='22222222-2222-4222-8222-222222222222';
const data=new Uint8Array([1,2,3]),meta={bytes:3,sha256:createHash('sha256').update(data).digest('hex')};
function fixture(change){
 const user={id:owner,email_confirmed_at:'confirmed'};
 let session={user,access_token:'old-token'};
 const client={auth:{getSession:async()=>({data:{session}}),getUser:async()=>({data:{user}})}};
 return privateModelLoader({client,projectUrl:'https://example.invalid',publishableKey:'sb_publishable_fixture',ownerId:owner,fetchImpl:async()=>{session=change(session);return new Response(data);}});
}
test('unchanged authenticated session accepts intact model',async()=>assert.deepEqual(await fixture(s=>s).download('v1/genesis.onnx',meta),data));
test('signout without auth event rejects stale token',async()=>assert.rejects(fixture(()=>null).download('v1/genesis.onnx',meta),/Session changed/));
test('account switch rejects still-valid old JWT',async()=>assert.rejects(fixture(s=>({...s,user:{...s.user,id:other}})).download('v1/genesis.onnx',meta),/Session changed/));
test('refresh during download fails closed; retry required',async()=>assert.rejects(fixture(s=>({...s,access_token:'new-token'})).download('v1/genesis.onnx',meta),/Session changed/));
