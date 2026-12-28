import test from 'node:test';import assert from 'node:assert/strict';import {ownerGenesisController} from './owner_genesis_controller.mjs';
const owner='11111111-1111-4111-8111-111111111111';
function fixture({user=owner,hold=false}={}){
 let current=user,listener,worker,clears=0,downloads=0,invalidations=0,unsubscribed=false;
 const client={auth:{getUser:async()=>({data:{user:current?{id:current,email_confirmed_at:'yes'}:null}}),onAuthStateChange:cb=>{listener=cb;return {data:{subscription:{unsubscribe(){unsubscribed=true;}}}};}}};
 const loader={download:async()=>{downloads++;return new Uint8Array([1,2,3]);},invalidate(){invalidations++;}};
 const ctl=ownerGenesisController({client,ownerId:owner,loader,assets:{model:{},tokenizer:{}},manifest:{},workerFactory:()=>worker={terminated:false,postMessage(data){this.last=data;if(data.type==='generate'&&hold)return;queueMicrotask(()=>this.onmessage({data:data.type==='init'?{id:data.id,ready:true}:{id:data.id,result:{answer:'Neural response.',verified:false}}}));},terminate(){this.terminated=true;}},onClear:()=>clears++});
 return {ctl,get worker(){return worker;},stats:()=>({clears,downloads,invalidations,unsubscribed}),logout(){current=null;listener('SIGNED_OUT',null);},change(id){current=id;listener('SIGNED_IN',{user:{id}});}};
}
test('owner starts and receives explicitly unverified neural output',async()=>{const f=fixture();await f.ctl.start();assert.equal(f.stats().downloads,2);assert.equal((await f.ctl.ask('context','question')).answer,'Neural response.');f.ctl.close();assert.ok(f.worker.terminated&&f.stats().unsubscribed);});
test('nonowner never downloads',async()=>{const f=fixture({user:'other'});await assert.rejects(f.ctl.start(),/Owner authorization/);assert.equal(f.stats().downloads,0);f.ctl.close();});
test('signout aborts generation and rejects stale answer',async()=>{const f=fixture({hold:true});await f.ctl.start();const p=f.ctl.ask('context','question');await new Promise(resolve=>setImmediate(resolve));const w=f.worker;assert.equal(w.last.type,'generate');f.logout();w.onmessage({data:{id:w.last.id,result:{answer:'stale',verified:false}}});await assert.rejects(p,/Session ended/);assert.ok(w.terminated);await assert.rejects(f.ctl.ask('','again'));f.ctl.close();});
test('account switch invalidates active worker',async()=>{const f=fixture();await f.ctl.start();f.change('other');assert.ok(f.worker.terminated);await assert.rejects(f.ctl.ask('','question'));f.ctl.close();});
test('close prevents reopening',async()=>{const f=fixture();f.ctl.close();await assert.rejects(f.ctl.start());assert.equal(f.stats().downloads,0);});
