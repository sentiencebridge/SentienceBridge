import test from 'node:test';
import assert from 'node:assert/strict';
import {buildCanonical,canonicalAssignment,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {makeCanonicalCases,evaluateCanonical} from './assumption-canonical-benchmark.mjs';
test('canonical worlds preserve shared and distinct anonymous identity patterns',()=>{
 const ep=makeCanonicalCases()[0],t=buildCanonical(ep.input,{limit:1024});
 assert.ok(t.complete);
 assert.equal(t.ids.length,3);
 assert.ok(t.worlds.length<t.cartesianCount);
 const [a,b,c]=t.ids;
 const x=canonicalAssignment(t,{[a]:'synthetic:unknown_a',[b]:'synthetic:unknown_b',[c]:'synthetic:unknown_a'});
 assert.equal(x[a],x[c]);assert.notEqual(x[a],x[b]);
 const y=canonicalAssignment(t,{[a]:'synthetic:unknown_c',[b]:'synthetic:unknown_d',[c]:'synthetic:unknown_c'});
 assert.deepEqual(x,y);
 assert.equal(buildCanonical(ep.input,{limit:1}).complete,false);
 assert.equal(summarizeCanonical(buildCanonical(ep.input,{limit:1})).assessment,'provenance-undetermined');
});
test('three disputes preserve exact conclusions under anonymous aliasing and partial resolution',()=>{
 const r=evaluateCanonical(makeCanonicalCases().filter((_,i)=>i%12===0),{bruteEvery:2});
 assert.equal(r.fullChecks,24);
 assert.equal(r.partialChecks,72);
 assert.ok(r.bruteChecks>0);
 assert.ok(r.canonicalWorlds<r.cartesianWorlds);
});
