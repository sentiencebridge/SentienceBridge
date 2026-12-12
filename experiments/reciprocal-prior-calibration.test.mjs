import test from 'node:test';
import assert from 'node:assert/strict';
import {mixturePrior,patternKey,patternProbabilities,priorScores} from './reciprocal-prior-calibration.mjs';
const domain=['named','novel0','novel1'],ids=['a','b'];
const table={complete:true,domain,ids,worlds:domain.flatMap(a=>domain.map(b=>({assumptions:{a,b},assessment:'test'})))};
const weights={a:{named:.8,novel0:.1,novel1:.1},b:{named:.6,novel0:.2,novel1:.2}};
test('mixture retains every world and is normalized',()=>{for(const a of [0,.5,1])for(const n of [.1,1,2]){const ws=mixturePrior(table,weights,a,n);assert.equal(ws.length,9);assert.ok(ws.every(w=>w.p>0));assert.ok(Math.abs(ws.reduce((s,w)=>s+w.p,0)-1)<1e-12);}});
test('anonymous permutations have same key and distinct equality patterns differ',()=>{assert.equal(patternKey(table,{a:'novel0',b:'novel1'}),patternKey(table,{a:'novel1',b:'novel0'}));assert.notEqual(patternKey(table,{a:'novel0',b:'novel1'}),patternKey(table,{a:'novel0',b:'novel0'}));});
test('pattern probability aggregates exchangeable slots',()=>{const ws=mixturePrior(table,weights,1,1);const p=patternProbabilities(table,ws);assert.ok(Math.abs(p.get(patternKey(table,{a:'novel0',b:'novel1'}))-2/9)<1e-12);assert.ok(Math.abs(priorScores(table,ws,{a:'novel0',b:'novel1'}).logLoss+Math.log(2/9))<1e-12);});
