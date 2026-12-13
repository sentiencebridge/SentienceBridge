import {test} from 'node:test';import assert from 'node:assert/strict';import {startLocalRecognition} from './voice-local-start-v165.test.mjs';
// Explicit one-shot user approval; revocation invalidates outstanding starts.
export function consentGate(opts){let granted=false,closed=false,active=null;return Object.freeze({grant(){if(closed||active)return false;granted=true;return true},start(){if(closed||active||!granted)return false;granted=false;active=startLocalRecognition({...opts,consent:true});return !!active},stop(){try{active?.stop()}finally{active=null;granted=false}},revoke(){closed=true;granted=false;try{active?.stop()}finally{active=null}}})}
function setup(){let n=0;class R{constructor(){this.processLocally=false}start(){n++}abort(){}}return {g:consentGate({Recognition:R,lang:'en-US',ready:true,secure:true,visible:true}),count:()=>n}}
test('explicit grant required for every start',()=>{const {g,count}=setup();assert(!g.start());g.grant();assert(g.start());g.stop();assert(!g.start());assert.equal(count(),1)});
test('revocation clears pending consent',()=>{const {g}=setup();g.grant();g.revoke();assert(!g.start());assert(!g.grant())});
test('duplicate active start rejected',()=>{const {g}=setup();g.grant();g.start();assert(!g.grant());assert(!g.start())});
