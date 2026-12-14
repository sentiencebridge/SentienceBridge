import {test} from 'node:test';import assert from 'node:assert/strict';import {assess} from './scenario-revision-calibration-v141.test.mjs';
export function auditAssessment(calibration,held){const r=assess(calibration,held);return {...r,action:r.eligible?'review-supported':'abstain',guarantee:false}}
const good=Array.from({length:20},()=>({confidence:.9,correct:true})),c=new Map([['a',good],['b',good]]);
test('supported independent audit is advisory only',()=>{const r=auditAssessment(c,new Map([['a',good.slice()],['b',good.slice()]]));assert.equal(r.action,'review-supported');assert.equal(r.guarantee,false)});
test('missing accepted support does not imply safety',()=>assert.equal(auditAssessment(c,new Map([['a',good],['b',[]]])).action,'abstain'));
