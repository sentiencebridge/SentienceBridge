// Synthetic session lifecycle tests of the actual staged controller (no hosted auth).
import {ownerGenesisController} from './owner_genesis_controller_v5.mjs';
import assert from 'node:assert/strict';
import {test} from 'node:test';
function fixture(){
 let authorized=true,listener,worker,clears=0,terminated=0,downloads=0,resolveGenerate;
 const client={auth:{getUser:async()=>({data:{user:authorized?{id:'owner',email_confirmed_at:'fixture'}:null}}),onAuthStateChange:cb=>{listener=cb;return {data:{subscription:{unsubscribe(){listener=null}}}}}}};
 const loader={invalidate(){},async download(){downloads++;return new Uint8Array([1,2]);}};
 const ctl=ownerGenesisController({client,ownerId:'owner',loader,assets:{model:{},tokenizer:{}},manifest:{},workerFactory:()=>worker={postMessage(m){if(m.type==='init')queueMicrotask(()=>worker.onmessage({data:{id:m.id,ready:true}}));else resolveGenerate=()=>worker.onmessage({data:{id:m.id,result:{answer:'fixture',verified:false}}});},terminate(){terminated++;}},onClear:()=>clears++});
 return {ctl,deny:()=>{authorized=false},signOut:()=>listener('SIGNED_OUT',null),complete:()=>resolveGenerate(),started:()=>!!resolveGenerate,stats:()=>({clears,terminated,downloads})};
}
test('revocation during generation withholds stale answer',async()=>{const f=fixture();await f.ctl.start();const p=f.ctl.ask('','?');while(!f.started())await new Promise(r=>setImmediate(r));f.deny();f.complete();await assert.rejects(p,/Owner authorization required/);assert.equal(f.stats().terminated,1);f.ctl.close();});
test('signout while generating rejects and ignores late reply',async()=>{const f=fixture();await f.ctl.start();const p=f.ctl.ask('','?');const checked=assert.rejects(p,/Session ended/);while(!f.started())await new Promise(r=>setImmediate(r));f.signOut();f.complete();await checked;assert.equal(f.stats().terminated,1);f.ctl.close();});
test('owner denial prevents downloads',async()=>{const f=fixture();f.deny();await assert.rejects(f.ctl.start(),/Owner authorization required/);assert.equal(f.stats().downloads,0);f.ctl.close();});
test('concurrent generation rejected',async()=>{const f=fixture();await f.ctl.start();const p=f.ctl.ask('','?');await assert.rejects(f.ctl.ask('','?'),/Model busy/);while(!f.started())await new Promise(r=>setImmediate(r));f.complete();assert.equal((await p).verified,false);f.ctl.close();});

test('explicit idle revalidation clears revoked session',async()=>{const f=fixture();await f.ctl.start();assert.equal(await f.ctl.revalidate(),true);f.deny();assert.equal(await f.ctl.revalidate(),false);assert.equal(f.stats().terminated,1);await assert.rejects(f.ctl.ask('','?'),/Model unavailable/);f.ctl.close();});
test('closed controller cannot revalidate',async()=>{const f=fixture();await f.ctl.start();f.ctl.close();assert.equal(await f.ctl.revalidate(),false);});
test('signout invalidates in-flight revalidation',async()=>{const f=fixture();await f.ctl.start();const p=f.ctl.revalidate();f.signOut();assert.equal(await p,false);f.ctl.close();});
