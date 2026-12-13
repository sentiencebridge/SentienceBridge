import {test} from 'node:test';import assert from 'node:assert/strict';import {visibilityConsent} from './voice-consent-visibility-v168.test.mjs';
// Discard consent on navigation; require explicit fresh setup on the next page.
export function pageConsent(opts,doc,win){const g=visibilityConsent(opts,doc);let disposed=false;const close=()=>{if(disposed)return;disposed=true;g.dispose();win.removeEventListener('pagehide',close)};win.addEventListener('pagehide',close);return Object.freeze({grant:()=>!disposed&&g.grant(),start:()=>!disposed&&g.start(),stop:()=>g.stop(),dispose:close})}
function setup(){let starts=0,stops=0;class R{constructor(){this.processLocally=false}start(){starts++}abort(){stops++}}const doc=new EventTarget(),win=new EventTarget();doc.visibilityState='visible';const g=pageConsent({Recognition:R,lang:'en-US',ready:true,secure:true,visible:true},doc,win);return {g,win,counts:()=>[starts,stops]}}
test('navigation aborts active capture',()=>{const x=setup();x.g.grant();x.g.start();x.win.dispatchEvent(new Event('pagehide'));assert.deepEqual(x.counts(),[1,1]);assert(!x.g.grant())});
test('pending consent invalidated on navigation',()=>{const x=setup();x.g.grant();x.win.dispatchEvent(new Event('pagehide'));assert(!x.g.start())});
test('repeated disposal safe',()=>{const x=setup();x.g.dispose();x.g.dispose();assert(!x.g.start())});
