import {test} from 'node:test';import assert from 'node:assert/strict';import {liveOwnerConsent} from './voice-consent-live-owner-v171.test.mjs';
// Bind recording consent to the host's current owner session epoch.
export function epochConsent(opts,doc,win,subscribe,readOwner){const owner=readOwner();const epoch=owner?.epoch;return liveOwnerConsent(opts,doc,win,subscribe,()=>{const now=readOwner();return typeof epoch==='string'&&epoch.length>0&&now?.authorized===true&&now.epoch===epoch})}
function fixture(){let o={authorized:true,epoch:'one'},starts=0;class R{constructor(){this.processLocally=false}start(){starts++}abort(){}}const doc=new EventTarget(),win=new EventTarget();doc.visibilityState='visible';const g=epochConsent({Recognition:R,lang:'en-US',ready:true,secure:true,visible:true},doc,win,()=>()=>{},()=>o);return {g,change:()=>o={authorized:true,epoch:'two'},starts:()=>starts}}
test('changed session cannot use prior recording consent',()=>{const x=fixture();assert(x.g.grant());x.change();assert(!x.g.start());assert.equal(x.starts(),0)});
test('unchanged authorized session can start',()=>{const x=fixture();assert(x.g.grant());assert(x.g.start());assert.equal(x.starts(),1);x.g.dispose()});
test('new owner session cannot acquire old gate',()=>{const x=fixture();x.change();assert(!x.g.grant())});
