import {test} from 'node:test';import assert from 'node:assert/strict';import {ownerConsent} from './voice-consent-owner-v170.test.mjs';
// Host checks current authorization before granting or using capture consent.
export function liveOwnerConsent(opts,doc,win,subscribe,isAuthorized){const g=ownerConsent(opts,doc,win,subscribe);const check=()=>{try{if(isAuthorized()===true)return true}catch{}g.dispose();return false};return Object.freeze({grant:()=>check()&&g.grant(),start:()=>check()&&g.start(),stop:()=>g.stop(),dispose:()=>g.dispose()})}
function fixture(){let permitted=true,starts=0;class R{constructor(){this.processLocally=false}start(){starts++}abort(){}}const doc=new EventTarget(),win=new EventTarget();doc.visibilityState='visible';const g=liveOwnerConsent({Recognition:R,lang:'en-US',ready:true,secure:true,visible:true},doc,win,()=>()=>{},()=>permitted);return {g,deny:()=>permitted=false,starts:()=>starts}}
test('authorization rechecked at start',()=>{const x=fixture();assert(x.g.grant());x.deny();assert(!x.g.start());assert.equal(x.starts(),0)});
test('unauthorized grant rejected',()=>{const x=fixture();x.deny();assert(!x.g.grant())});
test('authorized explicit consent works',()=>{const x=fixture();assert(x.g.grant());assert(x.g.start());assert.equal(x.starts(),1);x.g.dispose()});
