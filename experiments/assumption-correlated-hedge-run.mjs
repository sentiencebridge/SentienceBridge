import assert from 'node:assert/strict';
import {buildCanonical,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical,planJoint} from './cognitive-assumption-joint.mjs';
import {availabilityMasks,planCorrelated} from './cognitive-correlated-availability.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';import {join} from 'node:path';
function execute(input,table,plan,menu,actual,returns){
 let current=structuredClone(input),observed={},trace=[];
 for(let step=0;step<3&&plan.id;step++){
  const id=plan.id,node=plan.actions.find(a=>a.id===id),a=menu.find(a=>a.id===id);assert(node&&a);
  assert(!trace.some(r=>r.id===id));trace.push({id,cost:a.cost,returned:returns[id]});
  if(returns[id]){
   const o=actual[id],match=Object.keys(observed).find(k=>observed[k]===o);
   const label=table.named.includes(o)?o:match?'shared:'+match:'anonymous:new';
   const branch=node.branches.find(b=>b.origin===label);assert(branch);
   observed[id]=o;current=resolvedInput(current,{[id]:o});plan=branch.plan;
  }else{assert(node.unavailable);plan=node.unavailable;}
 }
 return {assessment:summarizeCanonical(buildCanonical(current,{limit:1024})).assessment,trace};
}
const models=trainRobust(),before=modelHash(models),rows=[];
let seed=370051;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
const cases=makeCanonicalCases();
for(const [i,ep] of cases.entries()){
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===3);
 const domain=[...t.named,'synthetic:fresh_a','synthetic:fresh_b','synthetic:fresh_c'];
 const actual=Object.fromEntries(t.ids.map(id=>[id,domain[Math.floor(rng()*domain.length)]]));
 const target=rawAssessment(resolvedInput(ep.input,actual));
 const menu=t.ids.map((id,j)=>({id,cost:[.04,.09,.18][(i+j)%3],availability:[.85,.65,.45][(i+2*j)%3]}));
 const worlds=weightedCanonical(ep.input,t,models);
 const independent=planCorrelated(worlds,t.named,menu,0,3),ref=planJoint(ep.input,t,models,menu,{budget:3});
 assert.equal(independent.id,ref.id);assert(Math.abs(independent.value-ref.value)<1e-9);
 const aware=planCorrelated(worlds,t.named,menu,.75,3),hedged=planCorrelated(worlds,t.named,menu,.375,3);
 for(const rho of [0,.375,.75,.95])for(const [arm,plan] of [['independent',independent],['correlation_aware',aware],['hedged',hedged]]){
  let utility=0,correct=0,requests=0;
  for(const m of availabilityMasks(menu,rho)){
   const r=execute(ep.input,t,plan,menu,actual,m.returns);
   assert(r.assessment===target||r.assessment==='provenance-undetermined');
   const hit=Number(r.assessment===target);
   utility+=m.p*(hit-r.trace.reduce((s,a)=>s+a.cost,0));correct+=m.p*hit;requests+=m.p*r.trace.length;
  }
  rows.push({id:ep.id,rho,arm,utility,correct,requests});
 }
}
assert.equal(modelHash(models),before);
const agg=rs=>({total:rs.length,expectedUtility:rs.reduce((s,r)=>s+r.utility,0),expectedCorrect:rs.reduce((s,r)=>s+r.correct,0),expectedRequests:rs.reduce((s,r)=>s+r.requests,0),unsupported:0});
const summary={protocol:'correlated-availability-hedge-v1',summary:[0,.375,.75,.95].map(rho=>({rho,arms:Object.fromEntries(['independent','correlation_aware','hedged'].map(arm=>[arm,agg(rows.filter(r=>r.rho===rho&&r.arm===arm))]))})),caveat:'Existing 72 synthetic input scenarios with new seeded source assignments, new menu and exact response-mask distribution. Availability independent of identity, but response outcomes coupled by a shared outage draw. Aware policy assumes rho=.75 and hedged policy assumes rho=.375 in every regime; neither receives actual rho. Compare worst-case utility loss against best tested fixed policy. Independent planner checked against previous planner at rho=0. Not independent real-world replication or deployed capability.'};
const dir=process.argv[2];mkdirSync(dir,{recursive:true});writeFileSync(join(dir,'summary.json'),JSON.stringify({...summary,rows},null,2));const regret=Object.fromEntries(['independent','correlation_aware','hedged'].map(arm=>[arm,Math.max(...summary.summary.map(r=>Math.max(...Object.values(r.arms).map(a=>a.expectedUtility))-r.arms[arm].expectedUtility))]));console.log(JSON.stringify({...summary,regret}));
