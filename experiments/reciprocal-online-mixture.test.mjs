import test from 'node:test';
import assert from 'node:assert/strict';
import {mixExperts,expertMass,fixedShare} from './reciprocal-online-mixture.mjs';
import {observe} from './reciprocal-informative-plan.mjs';
const a=[{assumptions:{a:0},assessment:'x',p:.8},{assumptions:{a:1},assessment:'y',p:.2}],b=[{assumptions:{a:0},assessment:'x',p:.2},{assumptions:{a:1},assessment:'y',p:.8}];
test('mixture retains every admissible explanation in every expert',()=>{const w=mixExperts([a,b],[.5,.5]);assert.equal(w.length,4);assert.deepEqual(expertMass(w,2),[.5,.5]);});
test('observed success updates expert mass through outcome likelihood',()=>{const w=mixExperts([a,b],[.5,.5]);const p=observe(w,'a',{kind:'success',origin:0},()=>.5);const m=expertMass(p.worlds,2);assert.ok(Math.abs(m[0]-.8)<1e-12);assert.ok(Math.abs(m[1]-.2)<1e-12);});
test('missing response may update expert weight without resolving identity',()=>{const w=mixExperts([a,b],[.5,.5]);const p=observe(w,'a',{kind:'failure'},(_,w)=>w.expert===0?.9:.1);assert.equal(p.worlds.length,4);assert.ok(Math.abs(expertMass(p.worlds,2)[0]-.1)<1e-12);});
test('fixed share preserves positive mass and allows recovery',()=>{assert.deepEqual(fixedShare([1,0],.2),[.9,.1]);assert.throws(()=>mixExperts([a,b],[1,0]));});
