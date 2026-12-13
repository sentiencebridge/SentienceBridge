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

const models=trainRobust(),before=modelHash(models),cases=makeCanonicalCases();
function random(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
const rng=random(1260297),arms=['independent','moderate','strong'],rows=[];
for(const [i,ep] of cases.entries()){
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===3);
 const worlds=weightedCanonical(ep.input,t,models);
 const domain=[...t.named,'synthetic:fresh_a','synthetic:fresh_b','synthetic:fresh_c'];
 for(const costScale of [1,2]){
  const menu=t.ids.map((id,j)=>({id,cost:costScale*[.025,.11,.21][(i+j)%3],availability:[.85,.65,.45][(i+2*j)%3]}));
  const plans=arms.map((a,j)=>planCorrelated(worlds,t.named,menu,[0,.5,.95][j],3));
  for(let rep=0;rep<12;rep++){
   const actual=Object.fromEntries(t.ids.map(id=>[id,domain[Math.floor(rng()*domain.length)]]));
   const target=rawAssessment(resolvedInput(ep.input,actual));
   const rho=[.15,.7,.9][rep%3],masks=availabilityMasks(menu,rho);let u=rng();
   const selected=masks.find(m=>(u-=m.p)<=0)??masks.at(-1);
   for(const [j,arm] of arms.entries()){
    const result=execute(ep.input,t,plans[j],menu,actual,selected.returns);
    assert(result.assessment===target||result.assessment==='provenance-undetermined');
    const correct=Number(result.assessment===target),requests=result.trace.length;
    rows.push({root:ep.id,costScale,rho,arm,correct,requests,utility:correct-result.trace.reduce((s,a)=>s+a.cost,0)});
   }
  }
 }
}
assert.equal(modelHash(models),before);
const mean=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
const report={protocol:'cognitive-correlation-v5',roots:cases.length,results:Object.fromEntries([1,2].map(c=>[c,Object.fromEntries(arms.map(a=>{const rs=rows.filter(r=>r.costScale===c&&r.arm===a);return[a,{n:rs.length,accuracy:mean(rs,'correct'),utility:mean(rs,'utility'),requests:mean(rs,'requests')}]}))])),byActualRho:Object.fromEntries([.15,.7,.9].map(rho=>[rho,Object.fromEntries(arms.map(a=>{const rs=rows.filter(r=>r.rho===rho&&r.arm===a);return[a,{n:rs.length,utility:mean(rs,'utility'),accuracy:mean(rs,'correct')}]}))])),unsupported:0,caveat:'Actual experimental provenance planner, fresh identities and response masks on reused synthetic structural roots. All use depth three; varied assumed dependence and held-out actual correlation values. Common sampled outcomes; no online adaptation.'};
console.log(JSON.stringify(report));const dir=process.argv[2];mkdirSync(dir,{recursive:true});writeFileSync(join(dir,'report.json'),JSON.stringify(report,null,2));
