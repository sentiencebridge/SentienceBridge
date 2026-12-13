import test from 'node:test';import assert from 'node:assert/strict';import {ownerGenesisController} from './owner_genesis_controller_v4.mjs';
const owner='11111111-1111-4111-8111-111111111111';
function fixture(){
 let auths=0,downloads=[],resolve,workerStarts=0,clear=0;
 const bytes=new Uint8Array([1,2,3]);let ctl;
 const client={auth:{getUser:async()=>{auths++;return {data:{user:{id:owner,email_confirmed_at:'fixture'}}};},onAuthStateChange:()=>({data:{subscription:{unsubscribe(){}}}})}};
 ctl=ownerGenesisController({client,ownerId:owner,loader:{download:path=>{downloads.push(path);return new Promise(r=>resolve=r)},invalidate(){}},assets:{model:{},tokenizer:{}},manifest:{},workerFactory:()=>{workerStarts++;throw Error('unexpected worker');},onClear:()=>clear++});
 return {ctl,bytes,downloads,get auths(){return auths},get starts(){return workerStarts},get clear(){return clear},finish(){resolve(bytes)}};
}
const tick=()=>new Promise(r=>setImmediate(r));
test('invalidate during first asset prevents second download and erases late bytes',async()=>{const f=fixture(),p=f.ctl.start();await tick();assert.equal(f.downloads.length,1);f.ctl.invalidate();f.finish();await assert.rejects(p,/Session ended/);assert.equal(f.downloads.length,1);assert.equal(f.starts,0);assert.deepEqual([...f.bytes],[0,0,0]);f.ctl.close();});
test('invalidate during second asset prevents final authorization and worker startup',async()=>{const f=fixture(),p=f.ctl.start();await tick();f.finish();await tick();assert.equal(f.downloads.length,2);f.ctl.invalidate();f.finish();await assert.rejects(p,/Session ended/);assert.equal(f.auths,1);assert.equal(f.starts,0);assert.deepEqual([...f.bytes],[0,0,0]);f.ctl.close();});
