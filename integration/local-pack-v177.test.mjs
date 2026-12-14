import {test} from 'node:test';
import assert from 'node:assert/strict';
import {bindLocalPack} from './local-pack-v172.mjs';
const tick=()=>new Promise(r=>setImmediate(r));
function fixture(){
 let epoch='one',allowed=true,installCalls=0,availableCalls=0,finish,revocation;
 const button=new EventTarget(),status={textContent:''};
 const Recognition={available:async args=>{assert.equal(args.processLocally,true);availableCalls++;return await new Promise(r=>{finish=r})},install:async()=>{installCalls++;return true}};
 const dispose=bindLocalPack({button,status,Recognition,requireGesture:()=>true,authorized:()=>allowed,visible:()=>true,readOwnerEpoch:()=>epoch,subscribeRevocation:f=>{revocation=f;return()=>{}}});
 return {button,status,click:()=>button.dispatchEvent(new Event('click')),finish:v=>finish(v),change:()=>{epoch='two'},revoke:()=>{allowed=false;revocation()},dispose,counts:()=>[availableCalls,installCalls]};
}
test('owner epoch changes while availability is pending: no installation',async()=>{let x=fixture();x.click();x.change();x.finish('downloadable');await tick();assert.deepEqual(x.counts(),[1,0]);assert(x.button.disabled);assert.equal(x.status.textContent,'Voice unavailable');x.click();assert.deepEqual(x.counts(),[1,0]);x.dispose()});
test('owner epoch changes while idle: no request',async()=>{let x=fixture();x.change();x.click();await tick();assert.deepEqual(x.counts(),[0,0]);x.dispose()});
test('revocation while availability pending fails closed',async()=>{let x=fixture();x.click();x.revoke();x.finish('downloadable');await tick();assert.deepEqual(x.counts(),[1,0]);assert(x.button.disabled);x.dispose()});
test('missing owner epoch fails closed',()=>{let button=new EventTarget(),status={};let calls=0;let dispose=bindLocalPack({button,status,Recognition:{available:()=>{calls++},install:()=>{}},requireGesture:()=>true,authorized:()=>true,visible:()=>true,readOwnerEpoch:()=>null,subscribeRevocation:()=>()=>{}});button.dispatchEvent(new Event('click'));assert.equal(calls,0);assert(button.disabled);dispose()});

test('revocation is sticky even if host authorization has not yet updated',async()=>{let callback,available=0;const button=new EventTarget(),status={};const dispose=bindLocalPack({button,status,Recognition:{available:async()=>{available++;return 'downloadable'},install:async()=>true},requireGesture:()=>true,authorized:()=>true,visible:()=>true,readOwnerEpoch:()=> 'owner',subscribeRevocation:f=>{callback=f;return()=>{}}});callback();button.dispatchEvent(new Event('click'));await tick();assert.equal(available,0);assert(button.disabled);dispose()});

test('observed unauthorized click permanently closes old owner control',async()=>{let allowed=true,calls=0;const button=new EventTarget(),status={};const dispose=bindLocalPack({button,status,Recognition:{available:async()=>{calls++;return 'available'},install:async()=>true},requireGesture:()=>true,authorized:()=>allowed,visible:()=>true,readOwnerEpoch:()=> 'same-owner',subscribeRevocation:()=>()=>{}});allowed=false;button.dispatchEvent(new Event('click'));allowed=true;button.dispatchEvent(new Event('click'));await tick();assert.equal(calls,0);assert(button.disabled);dispose()});

test('untrusted synthetic events cannot initiate pack download by default',async()=>{let calls=0;const button=new EventTarget(),status={};const dispose=bindLocalPack({button,status,Recognition:{available:async()=>{calls++;return 'downloadable'},install:async()=>true},authorized:()=>true,visible:()=>true,readOwnerEpoch:()=> 'owner',subscribeRevocation:()=>()=>{}});button.dispatchEvent(new Event('click'));await tick();assert.equal(calls,0);dispose()});

test('missing revocation subscription prevents all downloads',async()=>{let calls=0;const button=new EventTarget(),status={};const dispose=bindLocalPack({button,status,Recognition:{available:async()=>{calls++;return 'downloadable'},install:async()=>true},authorized:()=>true,visible:()=>true,readOwnerEpoch:()=> 'owner',requireGesture:()=>true,subscribeRevocation:()=>{throw Error('offline')}});button.dispatchEvent(new Event('click'));await tick();assert.equal(calls,0);assert(button.disabled);dispose()});
