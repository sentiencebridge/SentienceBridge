import test from 'node:test';import assert from 'node:assert/strict';
import {GRID,uniform,predictiveMean,predictive,traceLikelihood,update,policyIndex} from './cognitive-availability-filter.mjs';
const menu=['a','b','c'].map(id=>({id,availability:.5,cost:.02}));
test('unobserved returns marginalized exactly',()=>{for(const rho of GRID){assert.ok(Math.abs(traceLikelihood(menu,rho,[])-1)<1e-12);assert.ok(Math.abs(traceLikelihood(menu,rho,[{id:'a',returned:true}])-.5)<1e-12);}});
test('single return cannot identify coupling',()=>{const p=uniform();const q=update(p,menu,[{id:'b',returned:false}]);assert.ok(q.every((v,i)=>Math.abs(v-p[i])<1e-12));});
test('paired agreement favors shared outcomes; disagreement favors independence',()=>{const p=uniform(),a={id:'a',returned:true};assert.ok(predictiveMean(update(p,menu,[a,{id:'b',returned:true}]))>predictiveMean(p));assert.ok(predictiveMean(update(p,menu,[a,{id:'b',returned:false}]))<predictiveMean(p));});
test('reset prior permits recovery from a concentrated posterior',()=>{const p=[1,0,0,0,0,0];const q=predictive(p,.1);assert.ok(q.every(v=>v>0));assert.equal(policyIndex(p),0);assert.ok(Math.abs(q.reduce((a,b)=>a+b,0)-1)<1e-12);});
test('duplicate and unknown observations rejected',()=>{assert.throws(()=>traceLikelihood(menu,.5,[{id:'a',returned:true},{id:'a',returned:false}]));assert.throws(()=>traceLikelihood(menu,.5,[{id:'z',returned:true}]));});
