import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {buildCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical} from './cognitive-assumption-joint.mjs';
import {planCorrelated} from './cognitive-correlated-availability.mjs';
import {planBounded} from './cognitive-terminal-memo-v13.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const cases=makeCanonicalCases(),models=trainRobust(),before=modelHash(models);
const rounds=[];
for(let trial=0;trial<3;trial++){
const capacities=[false,true],result=Object.fromEntries(capacities.map(c=>[c,{expanded:0,calls:0,hits:0,evictions:0,peak:0,ms:0,keys:0,terminal:0}]));
for(const [i,ep] of cases.entries()){
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===3);
 const worlds=weightedCanonical(ep.input,t,models);
 const menu=t.ids.map((id,j)=>({id,cost:[.005,.07,.28][(i+j+trial)%3],availability:[.91,.52,.22][(i+2*j+trial)%3]}));
 for(const rho of [.1,.65,1])for(const depth of [1,2,3]){
 const reference=planCorrelated(worlds,t.named,menu,rho,depth);
 for(const terminalShortcut of ((i+trial)%2?capacities:[...capacities].reverse())){
  const start=performance.now(),m=planBounded(worlds,t.named,menu,rho,depth,{capacity:512,terminalShortcut}),elapsed=performance.now()-start;
  assert.deepEqual(m.plan,reference);
  assert(m.peak<=512);const r=result[terminalShortcut];r.keys+=m.keys;r.terminal+=m.terminal;r.expanded+=m.expanded;r.calls+=m.calls;r.ms+=elapsed;r.hits+=m.hits;r.evictions+=m.evictions;r.peak=Math.max(r.peak,m.peak);
 }
}
}
rounds.push(result);}
assert.equal(modelHash(models),before);
console.log(JSON.stringify({protocol:'cognitive-terminal-replication-v14',roots:cases.length,comparisons:cases.length*27,rounds,caveat:'Exact policy equivalence across nine depth and dependence combinations per existing synthetic root; three shifted cost/availability menus and alternating execution order on one CPU runner; not independent hardware replication. Terminal states skip key construction; expanded counter excludes short-circuited terminals in new arm. Compare keys and measured time, not expansion counts alone. Cache scoped to each invocation. No facts or policies changed.'}));
