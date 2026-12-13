import test from 'node:test';import assert from 'node:assert/strict';import {assessGroups} from './group-calibration-v68.mjs';
const p=Array.from({length:120},(_,i)=>({group:'g'+i,correct:true}));
test('valid groups report coverage and chosen rule',()=>{const r=assessGroups(p,[()=>true,()=>false]);assert.equal(r.selected,0);assert.equal(r.diagnostics[0].accepted,120);assert.equal(r.diagnostics[1].p,null);assert.equal(r.authority,false);});
test('invalid configuration fails even with no probes',()=>{for(const o of [{min:0},{alpha:2},{risk:NaN},{min:1.5}])assert.throws(()=>assessGroups([], [()=>true],o));assert.throws(()=>assessGroups(p,[()=>1]));});
test('duplicated evidence does not create independent support',()=>{const r=assessGroups(Array(300).fill({group:'same',correct:true}),[()=>true]);assert.equal(r.selected,null);assert.equal(r.diagnostics[0].accepted,1);});
test('multiple candidate correction and group failures remain visible',()=>{const r=assessGroups([...p,...p.slice(0,20).map(x=>({...x,correct:false}))],[()=>true]);assert.equal(r.selected,null);assert.equal(r.diagnostics[0].wrong,20);});
