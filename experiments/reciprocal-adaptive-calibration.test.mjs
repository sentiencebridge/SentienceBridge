import test from 'node:test';import assert from 'node:assert/strict';
import {adaptiveDesign} from './reciprocal-adaptive-calibration.mjs';
const r={accuracy:.75,baseline:10,fixed:11,counts:{4:Array(5).fill(15),8:Array(9).fill(15)}};
test('expensive calibration is skipped',()=>{const p=adaptiveDesign([r],2);assert.equal(p.start.action,'fixed');assert.equal(p.meanSamples,0);assert.equal(p.meanUtility,11);});
test('cheap beneficial calibration is selected once',()=>{const p=adaptiveDesign([r],.1);assert.equal(p.start.action,'sample');assert.ok(Math.abs(p.meanSamples-4)<1e-9);assert.ok(Math.abs(p.meanUtility-14.6)<1e-9);});
test('posterior mass and expected value agree',()=>{const p=adaptiveDesign([r,{...r,accuracy:.55}],.1);for(const s of p.states)assert.ok(Math.abs(s.posterior.reduce((a,b)=>a+b,0)-1)<1e-10);assert.ok(Math.abs(p.start.value-p.meanUtility)<1e-9);});
