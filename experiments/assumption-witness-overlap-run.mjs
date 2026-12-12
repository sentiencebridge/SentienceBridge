// Controlled witness-overlap intervention; fixed hidden truth, varied public receipts.
// Not a real-world distribution or a claim that disjoint receipts prove independence.
import assert from 'node:assert/strict';
import {buildCanonical,canonicalAssignment} from './cognitive-assumption-canonical.mjs';
import {fitJoint,jointWorlds,weightedCanonical} from './cognitive-assumption-joint.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {makeRobustEvaluation} from './assumption-robust-evaluation.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
function disjoint(ep,i){
 const x=structuredClone(ep),rs=x.input.ledger.records;
 assert.equal(rs.length,2);
 const occupied=new Set(rs[0].witnesses.map(w=>w.origin));
 // Keep one receipt when possible; otherwise introduce a synthetic decoy.
 const alternatives=['synthetic:a','synthetic:b','synthetic:c','synthetic:z','synthetic:decoy_u','synthetic:decoy_v'].filter(o=>!occupied.has(o));
 const kept=rs[1].witnesses.find(w=>!occupied.has(w.origin))?.origin;
 const one=kept??alternatives[i%alternatives.length];
 const remaining=alternatives.filter(o=>o!==one);
 const two=remaining[(i+1)%remaining.length];
 rs[1].witnesses=rs[1].witnesses.map((w,j)=>({...w,origin:j===i%2?one:two}));
 assert(rs[1].witnesses.every(w=>!occupied.has(w.origin)));
 assert.equal(new Set(rs[1].witnesses.map(w=>w.origin)).size,2);
 assert.deepEqual(x.truthOrigins,ep.truthOrigins);
 return x;
}
const models=trainRobust(),train=[...makeAssumptionEvaluation(),...makeResolutionEvaluation()],test=makeRobustEvaluation();
const old=fitJoint(train,models,buildCanonical);
const augmented=fitJoint([...train,...train.map(disjoint)],models,buildCanonical);
assert.equal(old.coefficients['disjoint-witness'].n,0);
assert.equal(augmented.coefficients['disjoint-witness'].n,train.length);
const before=modelHash({models,old,augmented}),rows=[];
for(const [i,original] of test.entries())for(const condition of ['original','disjoint']){
 const ep=condition==='disjoint'?disjoint(original,i+701):original;
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===2);
 const [a,b]=t.ids,truth=Number(ep.truthOrigins[a]===ep.truthOrigins[b]);
 const actual=canonicalAssignment(t,ep.truthOrigins);
 for(const [arm,j] of [['independent',null],['original-fit',old],['augmented-fit',augmented]]){
  const ws=j?jointWorlds(ep.input,t,models,j):weightedCanonical(ep.input,t,models);
  assert(Math.abs(ws.reduce((s,w)=>s+w.p,0)-1)<1e-9);
  assert(ws.every(w=>w.p>0));
  const p=ws.filter(w=>w.assumptions[a]===w.assumptions[b]).reduce((s,w)=>s+w.p,0);
  const mass=ws.find(w=>t.ids.every(id=>w.assumptions[id]===actual[id])).p;
  rows.push({episode:ep.id,family:ep.family,condition,arm,truth,p,brier:(p-truth)**2,logLoss:-Math.log(mass)});
 }
}
assert.equal(before,modelHash({models,old,augmented}));
const groups={};
for(const r of rows){
 const key=r.condition+'|'+r.arm,g=groups[key]??={n:0,brier:0,logLoss:0};g.n++;g.brier+=r.brier;g.logLoss+=r.logLoss;
}
for(const g of Object.values(groups)){g.brier/=g.n;g.logLoss/=g.n;}
const summary={protocol:'witness-overlap-intervention-v1',synthetic:true,train:train.length,heldOutEpisodes:test.length,original:old,augmented,groups,caveat:'Controlled artificial receipt interventions, not representative real-world witness data; same underlying truth in paired test cases. Two-dispute calibration only; no policy promotion or change to evidence conclusions.'};
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/witness-overlap';mkdirSync(dir,{recursive:true});writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows,null,2));
