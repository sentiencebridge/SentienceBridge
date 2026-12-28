import test from 'node:test';import assert from 'node:assert/strict';import {ownerGenesisController} from './owner_genesis_controller_v2.mjs';
const owner='11111111-1111-4111-8111-111111111111';
function setup(){
 let live=true,worker,clear=0,release,auths=0,generated=0;
 const client={auth:{getUser:async()=>{auths++;return live?{data:{user:{id:owner,email_confirmed_at:'fixture'}}}:{data:{user:null},error:true};},onAuthStateChange:()=>({data:{subscription:{unsubscribe(){}}}})}};
 const ctl=ownerGenesisController({client,ownerId:owner,loader:{download:async()=>new Uint8Array([1]),invalidate(){}},assets:{model:{},tokenizer:{}},manifest:{},workerFactory:()=>worker={terminated:false,postMessage(d){if(d.type==='init'){queueMicrotask(()=>this.onmessage({data:{id:d.id,ready:true}}));return;}generated++;release=()=>this.onmessage({data:{id:d.id,result:{answer:'synthetic',verified:false}}});},terminate(){this.terminated=true;}},onClear:()=>clear++});
 return {ctl,get worker(){return worker;},get generated(){return generated;},get clear(){return clear;},get auths(){return auths;},revoke(){live=false;},finish(){release();}};
}
const tick=()=>new Promise(r=>setImmediate(r));
test('remote revocation during generation withholds completed neural answer',async()=>{const f=setup();await f.ctl.start();const p=f.ctl.ask('','q');await tick();assert.equal(f.generated,1);f.revoke();f.finish();await assert.rejects(p,/Owner authorization required/);assert.equal(f.worker.terminated,true);assert.ok(f.clear>0);await assert.rejects(f.ctl.ask('','q'));f.ctl.close();});
test('overlapping request rejected without interrupting original request',async()=>{const f=setup();await f.ctl.start();const p=f.ctl.ask('','q');await assert.rejects(f.ctl.ask('','q2'),/Model busy/);await tick();assert.equal(f.generated,1);f.finish();assert.equal((await p).answer,'synthetic');const q=f.ctl.ask('','q3');await tick();f.finish();assert.equal((await q).answer,'synthetic');assert.equal(f.generated,2);f.ctl.close();});
test('revoked session before generation does not send worker request',async()=>{const f=setup();await f.ctl.start();f.revoke();await assert.rejects(f.ctl.ask('','q'),/Owner authorization required/);assert.equal(f.generated,0);assert.ok(f.worker.terminated);f.ctl.close();});
