import {test} from 'node:test';import assert from 'node:assert/strict';import {voicePolicy} from './voice-policy-v163.test.mjs';
// Discard late local capability results after cancellation or replacement.
export function capabilityProbe(){let epoch=0,closed=false;return Object.freeze({async probe(o){if(closed)return {ready:false,reason:'closed'};const e=++epoch;const r=await voicePolicy(o);return closed||e!==epoch?{ready:false,reason:'stale'}:r},cancel(){epoch++},dispose(){closed=true;epoch++}})}
const o={requested:true,secure:true,visible:true,lang:'en-US'};
test('late availability discarded after cancel',async()=>{let resolve;class R{get processLocally(){return true}static available(){return new Promise(r=>resolve=r)}}const p=capabilityProbe(),q=p.probe({...o,Recognition:R});p.cancel();resolve('available');assert.equal((await q).reason,'stale')});
test('disposed probe cannot restart',async()=>{const p=capabilityProbe();p.dispose();assert.equal((await p.probe(o)).reason,'closed')});
test('normal local result returned',async()=>{class R{get processLocally(){return true}static async available(){return 'available'}}assert.equal((await capabilityProbe().probe({...o,Recognition:R})).ready,true)});
