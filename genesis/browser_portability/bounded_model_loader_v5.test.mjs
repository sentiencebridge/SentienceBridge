import test from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {boundedModelLoader} from './bounded_model_loader_v5.mjs';
const owner='11111111-1111-4111-8111-111111111111',data=new Uint8Array([1,2,3]),meta={bytes:3,sha256:createHash('sha256').update(data).digest('hex')};
function fixture(fetchImpl,auth){
 const user={id:owner,email_confirmed_at:'fixture'},valid={data:{user}},session={data:{session:{user,access_token:'fixture'}}};
 return boundedModelLoader({client:{auth:{getUser:auth||(()=>Promise.resolve(valid)),getSession:()=>Promise.resolve(session)}},projectUrl:'https://example.invalid',publishableKey:'sb_publishable_fixture',ownerId:owner,fetchImpl},{timeoutMs:250});
}
const load=l=>l.download('v1/genesis.onnx',meta);
test('valid bytes pass',async()=>assert.deepEqual(await load(fixture(async()=>new Response(data))),data));
test('hung fetch abort and recover',async()=>{let called=0,signal;const l=fixture(async(_,opts)=>{if(++called===1){signal=opts.signal;return new Promise(()=>{});}return new Response(data);});await assert.rejects(load(l),/timed out/);assert.equal(signal.aborted,true);assert.deepEqual(await load(l),data);});
test('hung auth cannot start fetch',async()=>{let fetches=0;const l=fixture(async()=>{fetches++;return new Response(data);},()=>new Promise(()=>{}));await assert.rejects(load(l),/timed out/);assert.equal(fetches,0);});
test('explicit invalidate settles hung download',async()=>{const l=fixture(()=>new Promise(()=>{}));const p=load(l);await assert.rejects(load(l),/busy/);l.invalidate();await assert.rejects(p,/Session ended/);});
test('late fetch cannot release bytes after timeout',async()=>{let resolve;const l=fixture(()=>new Promise(r=>resolve=r));await assert.rejects(load(l),/timed out/);resolve(new Response(data));await new Promise(r=>setImmediate(r));});

test('immediate invalidation prevents even queued auth and fetch',async()=>{let auths=0,fetches=0;const l=fixture(async()=>{fetches++;return new Response(data);},async()=>{auths++;return {data:{user:{id:owner,email_confirmed_at:'fixture'}}};});const p=load(l);l.invalidate();await assert.rejects(p,/Session ended/);await new Promise(r=>setImmediate(r));assert.equal(auths,0);assert.equal(fetches,0);assert.deepEqual(await load(l),data);});
