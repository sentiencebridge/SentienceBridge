import {test} from 'node:test';import assert from 'node:assert/strict';import {diagnose} from './scenario-revision-metacognition-v136.test.mjs';
export function fitThreshold(rows){if(!Array.isArray(rows)||rows.length<20||rows.length>4096||rows.some(r=>typeof r.correct!=='boolean'||!Number.isFinite(r.confidence)||r.confidence<0||r.confidence>1))throw Error('calibration');for(const t of [.5,.6,.7,.8,.9,.95]){const kept=rows.filter(r=>r.confidence>=t);if(kept.length>=10&&kept.filter(r=>!r.correct).length/kept.length<=.1)return t}return null}
export function decision(d,t){return !d.abstain&&t!==null&&Math.max(...d.posterior)>=t}
test('held calibration can select conservative threshold',()=>{const rows=[...Array.from({length:10},()=>({confidence:.6,correct:false})),...Array.from({length:10},()=>({confidence:.9,correct:true}))];assert.equal(fitThreshold(rows),.7)});
test('conflict guard cannot be bypassed',()=>assert.equal(decision({abstain:true,posterior:[1,0]},.5),false));
test('insufficient support abstains',()=>assert.equal(fitThreshold(Array.from({length:20},()=>({confidence:.9,correct:false}))),null));
