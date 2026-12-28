import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyChangeDetector,establishBaseline,observeError,cautiousConfidence} from './cognitive-change-detector.mjs';
test('detects sustained error shift and tempers confidence',()=>{
 let d=establishBaseline(emptyChangeDetector({windowSize:8,minSamples:6,threshold:0.3}),Array(10).fill(0.1));
 for(let i=0;i<8;i++)d=observeError(d,{id:'shift_'+i,error:0.8});
 assert.equal(d.status,'possible-drift');assert.equal(d.alerts.length,1);
 assert.equal(cautiousConfidence(0.9,d),0.5);
 for(let i=0;i<8;i++)d=observeError(d,{id:'recover_'+i,error:0.1});
 assert.equal(d.status,'no-drift-detected');assert.equal(d.alerts.length,2);
 assert.equal(cautiousConfidence(0.9,d),0.9);
});
test('does not flag stable errors or accept duplicate observations',()=>{
 let d=establishBaseline(emptyChangeDetector(),Array(8).fill(0.1));
 for(let i=0;i<8;i++)d=observeError(d,{id:'stable_'+i,error:0.1});
 assert.equal(d.alerts.length,0);
 assert.throws(()=>observeError(d,{id:'stable_0',error:0.5}));
});
