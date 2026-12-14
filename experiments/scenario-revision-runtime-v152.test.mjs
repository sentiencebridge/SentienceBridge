import {test} from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {assessHistory} from './scenario-revision-runtime-v151.mjs';
// Reject evidence that is not demonstrably prior to the query. These times
// are host-supplied synthetic metadata, not a trusted clock.
export function chronologicalAssessment(cal,confirmation,queryTime){
 const fail=()=>({action:'abstain',eligible:false,guarantee:false});
 try{if(!Number.isSafeInteger(queryTime)||queryTime<0||!Array.isArray(cal)||!Array.isArray(confirmation)||cal.length>4096||confirmation.length>4096)return fail();
 const times=r=>Number.isSafeInteger(r?.observedAt)&&r.observedAt>=0&&r.observedAt<queryTime;
 if(!cal.every(times)||!confirmation.every(times))return fail();
 if(cal.length&&confirmation.length&&Math.max(...cal.map(r=>r.observedAt))>=Math.min(...confirmation.map(r=>r.observedAt)))return fail();
 return assessHistory(cal,confirmation)}catch{return fail()}
}
const make=(p,t)=>['a','b'].flatMap(g=>Array.from({length:300},(_,i)=>{let id=p+g+i;return {group:g,sampleId:id,streamId:id,originId:id,evidenceSha256:createHash('sha256').update(id).digest('hex'),confidence:.9,correct:true,observedAt:t}}));
test('prior disjoint historical evidence remains advisory',()=>assert.equal(chronologicalAssessment(make('c',1),make('h',2),3).action,'review-supported'));
test('future or interleaved confirmation fails closed',()=>{assert.equal(chronologicalAssessment(make('c',1),make('h',3),3).action,'abstain');assert.equal(chronologicalAssessment(make('c',2),make('h',1),3).action,'abstain')});
