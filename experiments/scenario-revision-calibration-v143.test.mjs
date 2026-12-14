import {test} from 'node:test';import assert from 'node:assert/strict';import {auditAssessment} from './scenario-revision-calibration-v142.test.mjs';
export function compareAudits(calibration,held){const r=auditAssessment(calibration,held);const groups=r.groups.map(g=>{const n=g.accepted;if(!n)return {...g,upper:null};const p=g.risk,z=1.96;return {...g,upper:(p+z*z/(2*n)+z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)}});return {...r,groups,nominalIndependentInterval:true,guarantee:false}}
const good=Array.from({length:20},()=>({confidence:.9,correct:true})),c=new Map([['a',good],['b',good]]);
test('zero observed error still has uncertainty',()=>{const r=compareAudits(c,c);assert(r.groups[0].upper>.1);assert.equal(r.guarantee,false)});
test('no support gives no interval',()=>assert.equal(compareAudits(c,new Map([['a',good],['b',[]]])).groups[1].upper,null));
