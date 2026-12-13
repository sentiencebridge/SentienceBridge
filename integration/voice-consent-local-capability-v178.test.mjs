import {test} from 'node:test';import assert from 'node:assert/strict';import {ownerVoiceGate} from './voice-consent-owner-init-v177.test.mjs';
// Only a host-verified installed local language pack may initialize capture.
export function localVoiceGate(opts,doc,win,subscribe,readOwner,clock,permission,subscribePermission,localReady){try{if(localReady(opts.lang)!==true)return null}catch{return null}return ownerVoiceGate(opts,doc,win,subscribe,readOwner,clock,permission,subscribePermission)}
function setup(ready){let subs=0;class R{constructor(){this.processLocally=false}start(){}abort(){}}const doc=new EventTarget(),win=new EventTarget();doc.visibilityState='visible';const sub=()=>{subs++;return()=>{}};const g=localVoiceGate({Recognition:R,lang:'en-US',ready:true,secure:true,visible:true},doc,win,sub,()=>({authorized:true,epoch:'e'}),()=>0,()=>true,sub,ready);return {g,subs:()=>subs}}
test('missing local pack never starts remote fallback',()=>{const x=setup(()=>false);assert.equal(x.g,null);assert.equal(x.subs(),0)});
test('capability read failure rejects',()=>assert.equal(setup(()=>{throw Error()}).g,null));
test('installed local pack still requires explicit grant',()=>{const premature=setup(lang=>lang==='en-US');assert(!premature.g.start());assert(!premature.g.grant());const x=setup(lang=>lang==='en-US');assert(x.g.grant());assert(x.g.start());x.g.dispose()});
