import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {buildCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical} from './cognitive-assumption-joint.mjs';
import {planCorrelated} from './cognitive-correlated-availability.mjs';
import {planBounded} from './cognitive-compact-memo-v12.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const cases=makeCanonicalCases(),models=trainRobust(),before=modelHash(models);
const capacities=[false,true],result=Object.fromEntries(capacities.map(c=>[c,{expanded:0,calls:0,hits:0,evictions:0,peak:0,ms:0}]));
for(const [i,ep] of cases.entries()){
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===3);
 const worlds=weightedCanonical(ep.input,t,models);
 const menu=t.ids.map((id,j)=>({id,cost:[.02,.08,.18][(i+j)%3],availability:[.95,.55,.3][(i+2*j)%3]}));
 for(const rho of [0,.5,.95])for(const depth of [1,2,3]){
 const reference=planCorrelated(worlds,t.named,menu,rho,depth);
 for(const compact of (i%2?capacities:[...capacities].reverse())){
  const start=performance.now(),m=planBounded(worlds,t.named,menu,rho,depth,{capacity:512,compact}),elapsed=performance.now()-start;
  assert.deepEqual(m.plan,reference);
  assert(m.peak<=512);const r=result[compact];r.expanded+=m.expanded;r.calls+=m.calls;r.ms+=elapsed;r.hits+=m.hits;r.evictions+=m.evictions;r.peak=Math.max(r.peak,m.peak);
 }
}
}
assert.equal(modelHash(models),before);
console.log(JSON.stringify({protocol:'cognitive-compact-memo-v12',roots:cases.length,comparisons:cases.length*9,result,caveat:'Exact policy equivalence across nine depth and dependence combinations per existing synthetic root; elapsed wall clock on one shared CPU runner, not independent repeated timing. Both variants use 512 entries. Compare exact ordered integer key encoding against JSON keys. Timings exploratory. Cache scoped to each invocation. No facts or policies changed.'}));
