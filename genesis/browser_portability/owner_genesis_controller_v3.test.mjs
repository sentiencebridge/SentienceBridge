import test from 'node:test';import assert from 'node:assert/strict';import {ownerGenesisController} from './owner_genesis_controller_v3.mjs';
const owner='11111111-1111-4111-8111-111111111111';
function setup(){
 let mode='valid',worker,cleared=0,generated=0,late;
 const valid={data:{user:{id:owner,email_confirmed_at:'fixture'}}};
 const client={auth:{getUser:()=>mode==='hang'?new Promise(r=>{late=r;}):Promise.resolve(valid),onAuthStateChange:()=>({data:{subscription:{unsubscribe(){}}}})}};
 const ctl=ownerGenesisController({client,ownerId:owner,authorizationTimeoutMs:25,loader:{download:async()=>new Uint8Array([1]),invalidate(){}},assets:{model:{},tokenizer:{}},manifest:{},workerFactory:()=>worker={terminated:false,postMessage(d){if(d.type==='init'){queueMicrotask(()=>this.onmessage({data:{id:d.id,ready:true}}));return;}generated++;mode='hang';queueMicrotask(()=>this.onmessage({data:{id:d.id,result:{answer:'synthetic',verified:false}}}));},terminate(){this.terminated=true;}},onClear:()=>cleared++});
 return {ctl,hang(){mode='hang';},restore(){mode='valid';},late(){late?.(valid);},get worker(){return worker;},get cleared(){return cleared;},get generated(){return generated;}};
}
test('unresponsive initial verification fails closed',async()=>{const f=setup();f.hang();await assert.rejects(f.ctl.start(),/timed out/);assert.equal(f.worker,undefined);f.late();await assert.rejects(f.ctl.ask('','q'),/unavailable/);f.ctl.close();});
test('unresponsive post-inference verification withholds result and terminates worker',async()=>{const f=setup();await f.ctl.start();await assert.rejects(f.ctl.ask('','q'),/timed out/);assert.equal(f.generated,1);assert.ok(f.worker.terminated);assert.ok(f.cleared);f.late();await assert.rejects(f.ctl.ask('','q'),/unavailable/);f.restore();await f.ctl.start();f.ctl.close();});
