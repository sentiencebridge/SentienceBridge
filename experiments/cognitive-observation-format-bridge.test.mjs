import test from 'node:test';
import assert from 'node:assert/strict';
import {adaptObservationCase,inspectObservationCase} from './cognitive-observation-format-bridge.mjs';

test('latest observation per origin wins; reprints and unrelated claims have no weight',()=>{
 const c={id:'case_one',query:'beacon flashes violet',events:[
 {id:'a',kind:'observation',origin:'alpha',claim:'beacon flashes violet',stance:'supports'},
 {id:'b',kind:'observation',origin:'beta',claim:'beacon flashes violet',stance:'supports'},
 {id:'c',kind:'reprint',origin:'alpha',claim:'beacon flashes violet',stance:'opposes'},
 {id:'d',kind:'observation',origin:'alpha',claim:'beacon flashes violet',stance:'opposes'},
 {id:'e',kind:'observation',origin:'gamma',claim:'gauge rotates clockwise',stance:'supports'}
 ]};
 const a=adaptObservationCase(c);
 assert.deepEqual(a.activeSupportingIds,['b']);
 assert.deepEqual(a.activeOpposingIds,['d']);
 assert.equal(a.memories.length,2);
 assert.equal(inspectObservationCase(c).assessment,'contested');
});
test('two independent supporting origins yield provisional support, not verified truth',()=>{
 const c={id:'case_two',query:'sample emits light',events:[
 {id:'a',kind:'observation',origin:'alpha',claim:'sample emits light',stance:'supports'},
 {id:'b',kind:'observation',origin:'beta',claim:'sample emits light',stance:'supports'}
 ]};
 assert.equal(inspectObservationCase(c).assessment,'provisionally-supported');
});
test('empty matching evidence is unassessed',()=>{
 assert.equal(inspectObservationCase({id:'case_three',query:'capsule conducts heat',events:[]}).assessment,'unassessed');
});
test('duplicate event IDs and malformed events fail closed',()=>{
 const e={id:'a',kind:'observation',origin:'alpha',claim:'sample emits light',stance:'supports'};
 assert.throws(()=>adaptObservationCase({id:'case_four',query:'sample emits light',events:[e,e]}),TypeError);
});
