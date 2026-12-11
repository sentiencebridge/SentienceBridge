import {buildCanonical,canonicalAssignment,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {planCanonical,weightedCanonical} from './cognitive-assumption-canonical-plan.mjs';
import {robustWeights} from './cognitive-assumption-robust.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
// Independent concrete reference: evaluate all finite named and anonymous
// assignments, then condition on literal observed origins.
export function referencePosterior(input,t,models,menu,budget,observed={}){
 const weights=Object.fromEntries(t.ids.map(id=>[id,robustWeights(input,t,id,models,'robust')]));
 const worlds=[];
 function visit(i,a,p){
  if(i===t.ids.length){worlds.push({a,p,assessment:rawAssessment(resolvedInput(input,a))});return;}
  const id=t.ids[i];for(const origin of t.domain)visit(i+1,{...a,[id]:origin},p*weights[id][origin]);
 }
 visit(0,{},1);
 function solve(ws,actions,left){
  if(new Set(ws.map(w=>w.assessment)).size===1)return {id:null,value:1,actions:[]};
  if(!left||!actions.length)return {id:null,value:0,actions:[]};
  const total=ws.reduce((s,w)=>s+w.p,0);
  const ranked=actions.map(a=>{
   const rest=actions.filter(b=>b.id!==a.id),groups=new Map();
   for(const w of ws){const o=w.a[a.id];if(!groups.has(o))groups.set(o,[]);groups.get(o).push(w);}
   let gain=0;
   for(const g of groups.values())gain+=g.reduce((s,w)=>s+w.p,0)/total*solve(g,rest,left-1).value;
   return {id:a.id,expected:a.availability*gain+(1-a.availability)*solve(ws,rest,left-1).value-a.cost};
  }).sort((a,b)=>b.expected-a.expected||a.id.localeCompare(b.id));
  return {id:ranked[0].expected>1e-12?ranked[0].id:null,value:Math.max(0,ranked[0].expected),actions:ranked};
 }
 // Map genuinely observed unknown names to distinct concrete slots, in
 // observation order. Symmetry makes the specific slot choice irrelevant.
 const aliases=new Map(),assigned={};
 for(const [id,origin] of Object.entries(observed)){
  if(t.named.includes(origin))assigned[id]=origin;
  else {if(!aliases.has(origin))aliases.set(origin,t.slots[aliases.size]);assigned[id]=aliases.get(origin);}
 }
 const matching=worlds.filter(w=>Object.entries(assigned).every(([id,o])=>w.a[id]===o));
 if(!matching.length)throw Error('Empty reference posterior');
 return solve(matching,menu,budget);
}
const rng=seed=>()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
const menuFor=(t,i)=>t.ids.map((id,j)=>({id,cost:[.08,.16,.28][(i+j)%3],availability:[.45,.75,1][(Math.floor(i/3)+j)%3]}));
function execute(input,menu,actual,returned,models,budget,mode){
 let current=structuredClone(input),remaining=structuredClone(menu),cost=0,trace=[];
 for(let step=0;step<budget;step++){
  const t=buildCanonical(current,{limit:1024}),plan=planCanonical(current,t,models,remaining,{budget:budget-step,mode});
  if(!t.complete)throw Error(t.reason);
  if(!plan.id)break;
  const a=remaining.find(x=>x.id===plan.id);cost+=a.cost;
  trace.push({id:a.id,value:plan.value,returned:returned[a.id],cost:a.cost});
  remaining=remaining.filter(x=>x.id!==a.id);
  if(returned[a.id])current=resolvedInput(current,{[a.id]:actual[a.id]});
 }
 return {assessment:summarizeCanonical(buildCanonical(current,{limit:1024})).assessment,cost,trace};
}
// Execute the already-computed contingent policy, preserving the initial
// probability model. Only successful queries reveal an identity.
export function executePosterior(input,menu,actual,returned,models,budget=3,{audit=false}={}){
 const initial=buildCanonical(input,{limit:1024});
 if(!initial.complete)throw Error(initial.reason);
 let plan=planCanonical(input,initial,models,menu,{budget}),current=structuredClone(input);
 let remaining=structuredClone(menu),cost=0,trace=[],observed={},checks=0,maxError=0;
 for(let step=0;step<=budget;step++){
  const fresh=buildCanonical(current,{limit:1024});
  if(!fresh.complete)throw Error(fresh.reason);
  if(audit){
   const ref=referencePosterior(input,initial,models,remaining,budget-step,observed);
   maxError=Math.max(maxError,Math.abs(plan.value-ref.value));checks++;
   if(Math.abs(plan.value-ref.value)>1e-9||Boolean(plan.id)!==Boolean(ref.id))throw Error('Conditional plan mismatch');
   for(const action of plan.actions){
    const x=ref.actions.find(a=>a.id===action.id);
    if(!x||Math.abs(x.expected-action.expected)>1e-9)throw Error('Conditional action mismatch');
   }
  }
  if(!plan.id||step===budget)break;
  const action=remaining.find(a=>a.id===plan.id),node=plan.actions.find(a=>a.id===plan.id);
  if(!action||!node)throw Error('Invalid contingent plan');
  cost+=action.cost;remaining=remaining.filter(a=>a.id!==action.id);
  const origin=returned[action.id]?actual[action.id]:null;
  let key=null;
  if(origin){
   if(initial.named.includes(origin))key=origin;
   else{
    const shared=Object.keys(observed).find(id=>observed[id]===origin);
    key=shared?'shared:'+shared:'anonymous:new';
   }
   const branch=node.branches.find(b=>b.origin===key);
   if(!branch)throw Error('Observed outcome outside policy');
   observed[action.id]=origin;
   current=resolvedInput(current,{[action.id]:origin});
   trace.push({id:action.id,cost:action.cost,returned:true,branch:key,probability:branch.probability,value:plan.value});
   plan=branch.plan;
  }else{
   trace.push({id:action.id,cost:action.cost,returned:false,branch:'unavailable',value:plan.value});
   plan=node.unavailable;
  }
 }
 // Conclusions always come from rebuilt sound environments, never a plan.
 return {assessment:summarizeCanonical(buildCanonical(current,{limit:1024})).assessment,cost,trace,checks,maxError};
}
function oracle(input,menu,actual,returned,target,budget){
 let v=Number(summarizeCanonical(buildCanonical(input,{limit:1024})).assessment===target);
 if(!budget)return v;
 for(const a of menu){
  const next=returned[a.id]?resolvedInput(input,{[a.id]:actual[a.id]}):input;
  v=Math.max(v,oracle(next,menu.filter(b=>b.id!==a.id),actual,returned,target,budget-1)-a.cost);
 }
 return v;
}
export function evaluatePosterior(models=trainRobust(),episodes=makeCanonicalCases(),{bruteEvery=12}={}){
 const hash=modelHash(models),rows=[];let exactComparisons=0,maxError=0;
 for(const [i,ep] of episodes.entries()){
  const before=JSON.stringify(ep.input),t=buildCanonical(ep.input,{limit:1024}),menu=menuFor(t,i);
  if(!t.complete)throw Error(t.reason);
  for(const condition of ['named','novel','distinct']){
   const actual={...ep.truthOrigins,mem_third:i%2?'synthetic:a':'synthetic:z'};
   if(condition!=='named'){
    actual[t.ids[0]]='synthetic:revealed_x';actual[t.ids[2]]=condition==='novel'?'synthetic:revealed_x':'synthetic:revealed_y';
    if(condition==='distinct')actual[t.ids[1]]='synthetic:revealed_z';
   }
   const draw=rng((Math.imul(i+91487,2654435761))>>>0);for(let j=0;j<4;j++)draw();
   const returned=Object.fromEntries(menu.map(a=>[a.id,draw()<a.availability]));
   const target=rawAssessment(resolvedInput(ep.input,actual)),upper=oracle(ep.input,menu,actual,returned,target,3);
   for(const name of ['recompute','posterior']){
    const r=name==='posterior'?executePosterior(ep.input,menu,actual,returned,models,3,{audit:i%bruteEvery===0}):execute(ep.input,menu,actual,returned,models,3,'lookahead');
    exactComparisons+=r.checks??0;maxError=Math.max(maxError,r.maxError??0);
    const correct=r.assessment===target;
    rows.push({episode:ep.id,condition,mode:name,...r,target,correct,unsupported:r.assessment!=='provenance-undetermined'&&!correct,utility:Number(correct)-r.cost,oracle:upper});
   }
  }
  if(JSON.stringify(ep.input)!==before)throw Error('Input mutated');
 }
 if(hash!==modelHash(models))throw Error('Model mutated');
 const aggregate=rs=>Object.fromEntries(['recompute','posterior'].map(mode=>{
  const r=rs.filter(x=>x.mode===mode);return [mode,{total:r.length,correct:r.filter(x=>x.correct).length,unsupported:r.filter(x=>x.unsupported).length,requests:r.reduce((s,x)=>s+x.trace.length,0),cost:r.reduce((s,x)=>s+x.cost,0),utility:r.reduce((s,x)=>s+x.utility,0),oracleGap:r.reduce((s,x)=>s+x.oracle-x.utility,0)}];
 }));
 return {protocol:'canonical-posterior-v1',synthetic:true,scenarios:episodes.length,evalRuns:rows.length,exactComparisons,maxError,overall:aggregate(rows),byCondition:Object.fromEntries(['named','novel','distinct'].map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),rows,caveat:'Both policies use the same initial independent finite prior and three-query budget. Posterior follows precomputed contingent branches; recompute rebuilds priors after observations. Final assessments use rebuilt environments in both arms. Query availability is independent of origin and supplied to the planner. Reference checks observed branches against literal finite enumeration on a subset. Novel identities use anonymous exchangeability. New outcome seed and identity conditions reuse structural fixtures; no real-world validation.'};
}
