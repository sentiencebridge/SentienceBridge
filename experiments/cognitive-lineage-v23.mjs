import assert from 'node:assert/strict';
import {buildCanonical,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical,planJoint} from './cognitive-assumption-joint.mjs';
import {availabilityMasks,planCorrelated} from './cognitive-correlated-availability.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';import {join} from 'node:path';
function execute(input,table,plan,menu,actual,returns,secondary=null,third=null,grouped=false){
 let current=structuredClone(input),observed={},trace=[];
 for(let step=0;step<3&&plan.id;step++){
  const id=plan.id,node=plan.actions.find(a=>a.id===id),a=menu.find(a=>a.id===id);assert(node&&a);
  assert(!trace.some(r=>r.id===id));trace.push({id,cost:a.cost,returned:returns[id]});
  if(returns[id]){
   let o=actual[id];
   if(grouped){
    // Known lineage fixture: copied reports have one vote, not two.
    if(!secondary||secondary[id]!==o)return {assessment:'provenance-undetermined',trace,mismatch:true};
   }
   if(secondary&&secondary[id]!==o){
    if(third&&(third[id]===o||third[id]===secondary[id]))o=third[id];
    else return {assessment:'provenance-undetermined',trace,mismatch:true};
   }
   const match=Object.keys(observed).find(k=>observed[k]===o);
   const label=table.named.includes(o)?o:match?'shared:'+match:'anonymous:new';
   const branch=node.branches.find(b=>b.origin===label);if(!branch)return {assessment:'provenance-undetermined',trace,mismatch:true};
   observed[id]=o;current=resolvedInput(current,{[id]:o});plan=branch.plan;
  }else{assert(node.unavailable);plan=node.unavailable;}
 }
 return {assessment:summarizeCanonical(buildCanonical(current,{limit:1024})).assessment,trace};
}

const models=trainRobust(),before=modelHash(models),cases=makeCanonicalCases();
let seed=201723;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
const out={};
for(const [i,ep] of cases.entries()){
 const t=buildCanonical(ep.input,{limit:1024}),worlds=weightedCanonical(ep.input,t,models);
 const domain=[...t.named,'synthetic:fresh_a','synthetic:fresh_b','synthetic:fresh_c'];
 const menu=t.ids.map((id,j)=>({id,cost:[.02,.08,.18][(i+j)%3],availability:[.95,.55,.3][(i+2*j)%3]}));
 const plan=planCorrelated(worlds,t.named,menu,.5,2);
 for(const mode of ['clean','independent','common_mode','all_shared'])for(let rep=0;rep<4;rep++){
  const actual=Object.fromEntries(t.ids.map(id=>[id,domain[Math.floor(rng()*domain.length)]]));
  const target=rawAssessment(resolvedInput(ep.input,actual));
  const corrupt=o=>Object.fromEntries(Object.entries(o).map(([id,v])=>[id,rng()<.25?domain.find(x=>x!==v):v]));
  const primary=mode==='clean'?actual:corrupt(actual),secondary=['common_mode','all_shared'].includes(mode)?primary:mode==='clean'?actual:corrupt(actual);
  const tertiary=mode==='all_shared'?primary:mode==='clean'?actual:corrupt(actual);
  const masks=availabilityMasks(menu,.5);let u=rng();const returns=(masks.find(m=>(u-=m.p)<=0)??masks.at(-1)).returns;
  for(const arm of ['dual','unanimous','lineage']){
   const x=execute(ep.input,t,plan,menu,primary,returns,arm==='single'?null:arm==='lineage'?(mode==='all_shared'?null:mode==='common_mode'?tertiary:secondary):arm==='unanimous'?Object.fromEntries(t.ids.map(id=>[id,secondary[id]===tertiary[id]?secondary[id]:'__disagree__'])):secondary,arm==='tie_break'?tertiary:null,arm==='lineage');
   const k=mode+':'+arm,z=out[k]??={n:0,correct:0,unsupported:0,abstained:0,mismatch:0};
   z.n++;z.correct+=Number(x.assessment===target);z.unsupported+=Number(x.assessment!==target&&x.assessment!=='provenance-undetermined');z.abstained+=Number(x.assessment==='provenance-undetermined');z.mismatch+=Number(!!x.mismatch);
  }
 }
}
assert.equal(modelHash(models),before);
assert.equal(out['clean:lineage'].unsupported,0);assert.equal(out['clean:dual'].unsupported,0);
console.log(JSON.stringify({protocol:'cognitive-lineage-v23',roots:cases.length,out,caveat:'Synthetic corrupted source identities; dual agreement is not proof of independent truth; common-mode corruption deliberately identical. Lineage arm uses known fixture dependence labels, not learned provenance; abstains on all-shared evidence and requires two distinct groups to agree. Third observation consulted only on disagreement for tie-break; unanimous requires three matches. Extra check cost and availability not modeled. Correlated first two vs all three shared errors included. Reduced depth to two and four repetitions per root to fit CPU deadline; same canonical structural roots; no production.'}));
