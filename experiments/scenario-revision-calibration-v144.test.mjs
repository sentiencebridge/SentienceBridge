import {test} from 'node:test';import assert from 'node:assert/strict';import {compareAudits} from './scenario-revision-calibration-v143.test.mjs';
export function cautiousAssessment(calibration,held){const r=compareAudits(calibration,held);return {...r,action:r.eligible&&r.groups.every(g=>g.upper!==null&&g.upper<=.1)?'review-supported':'abstain',guarantee:false}}
const good=n=>Array.from({length:n},()=>({confidence:.9,correct:true}));
test('small perfect samples still abstain',()=>{const c=new Map([['a',good(20)],['b',good(20)]]);assert.equal(cautiousAssessment(c,c).action,'abstain')});
test('larger supported samples pass nominal interval screen',()=>{const c=new Map([['a',good(100)],['b',good(100)]]);assert.equal(cautiousAssessment(c,c).action,'review-supported')});
