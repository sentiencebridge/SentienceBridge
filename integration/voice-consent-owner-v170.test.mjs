import {test} from 'node:test';import assert from 'node:assert/strict';import {pageConsent} from './voice-consent-pagehide-v169.test.mjs';
// Host-supplied revocation subscription closes the entire consent lifecycle.
export function ownerConsent(opts,doc,win,subscribe){const g=pageConsent(opts,doc,win);let closed=false,unsubscribe=()=>{};const close=()=>{if(closed)return;closed=true;g.dispose();unsubscribe()};unsubscribe=subscribe(close);if(closed)unsubscribe();return Object.freeze({grant:()=>!closed&&g.grant(),start:()=>!closed&&g.start(),stop:()=>g.stop(),dispose:close})}
function setup(){let stops=0,rev;class R{constructor(){this.processLocally=false}start(){}abort(){stops++}}const doc=new EventTarget(),win=new EventTarget();doc.visibilityState='visible';const g=ownerConsent({Recognition:R,lang:'en-US',ready:true,secure:true,visible:true},doc,win,fn=>{rev=fn;return()=>{}});return {g,revoke:()=>rev(),stops:()=>stops}}
test('owner revocation stops active recording',()=>{const x=setup();x.g.grant();x.g.start();x.revoke();assert.equal(x.stops(),1);assert(!x.g.start())});
test('owner revocation clears unused consent',()=>{const x=setup();x.g.grant();x.revoke();assert(!x.g.start());assert(!x.g.grant())});
test('disposal is idempotent',()=>{const x=setup();x.g.dispose();x.g.dispose();assert(!x.g.grant())});
