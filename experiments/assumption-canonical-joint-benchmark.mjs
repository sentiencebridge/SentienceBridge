import {buildCanonical,canonicalAssignment,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {planCanonical,weightedCanonical} from './cognitive-assumption-canonical-plan.mjs';
import {robustWeights} from './cognitive-assumption-robust.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {fitJoint,jointWorlds,planJoint} from './cognitive-assumption-joint.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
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
export function executeJoint(input,menu,actual,returned,models,budget=3,{joint=null}={}){
 const initial=buildCanonical(input,{limit:1024});
 if(!initial.complete)throw Error(initial.reason);
 let plan=planJoint(input,initial,models,menu,{budget,joint}),current=structuredClone(input);
 let remaining=structuredClone(menu),cost=0,trace=[],observed={},checks=0,maxError=0;
 for(let step=0;step<=budget;step++){
  const fresh=buildCanonical(current,{limit:1024});
  if(!fresh.complete)throw Error(fresh.reason);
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
export function evaluateJoint(models=trainRobust(),episodes=makeCanonicalCases()){
 const joint=fitJoint([...makeAssumptionEvaluation(),...makeResolutionEvaluation()],models,buildCanonical);
 const hash=modelHash({models,joint}),rows=[];
 for(const [i,ep] of episodes.entries()){
  const before=JSON.stringify(ep.input),t=buildCanonical(ep.input,{limit:1024}),menu=menuFor(t,i);
  if(!t.complete)throw Error(t.reason);
  for(const condition of ['named','novel','distinct']){
   const actual={...ep.truthOrigins,mem_third:i%2?'synthetic:a':'synthetic:z'};
   if(condition!=='named'){
    actual[t.ids[0]]='synthetic:revealed_x';actual[t.ids[2]]=condition==='novel'?'synthetic:revealed_x':'synthetic:revealed_y';
    if(condition==='distinct')actual[t.ids[1]]='synthetic:revealed_z';
   }
   const draw=rng((Math.imul(i+192731,2654435761))>>>0);for(let j=0;j<4;j++)draw();
   const returned=Object.fromEntries(menu.map(a=>[a.id,draw()<a.availability]));
   const target=rawAssessment(resolvedInput(ep.input,actual)),upper=oracle(ep.input,menu,actual,returned,target,3);
   for(const name of ['independent','joint']){
    const ws=name==='joint'?jointWorlds(ep.input,t,models,joint):weightedCanonical(ep.input,t,models);
    const mapped=canonicalAssignment(t,actual),mass=ws.find(w=>t.ids.every(id=>w.assumptions[id]===mapped[id])).p;
    let brier=0,pairs=0;
    for(let j=0;j<t.ids.length;j++)for(let k=j+1;k<t.ids.length;k++){
     const a=t.ids[j],b=t.ids[k],p=ws.filter(w=>w.assumptions[a]===w.assumptions[b]).reduce((s,w)=>s+w.p,0);
     brier+=(p-Number(actual[a]===actual[b]))**2;pairs++;
    }
    const r=executeJoint(ep.input,menu,actual,returned,models,3,{joint:name==='joint'?joint:null});
    const correct=r.assessment===target;
    rows.push({episode:ep.id,condition,mode:name,...r,pairBrier:brier/pairs,patternLogLoss:-Math.log(mass),target,correct,unsupported:r.assessment!=='provenance-undetermined'&&!correct,utility:Number(correct)-r.cost,oracle:upper});
   }
  }
  if(JSON.stringify(ep.input)!==before)throw Error('Input mutated');
 }
 if(hash!==modelHash({models,joint}))throw Error('Model mutated');
 const aggregate=rs=>Object.fromEntries(['independent','joint'].map(mode=>{
  const r=rs.filter(x=>x.mode===mode);return [mode,{total:r.length,correct:r.filter(x=>x.correct).length,unsupported:r.filter(x=>x.unsupported).length,requests:r.reduce((s,x)=>s+x.trace.length,0),cost:r.reduce((s,x)=>s+x.cost,0),utility:r.reduce((s,x)=>s+x.utility,0),oracleGap:r.reduce((s,x)=>s+x.oracle-x.utility,0),meanPairBrier:r.reduce((s,x)=>s+x.pairBrier,0)/r.length,meanPatternLogLoss:r.reduce((s,x)=>s+x.patternLogLoss,0)/r.length}];
 }));
 return {protocol:'canonical-joint-v1',synthetic:true,scenarios:episodes.length,evalRuns:rows.length,joint,overall:aggregate(rows),byCondition:Object.fromEntries(['named','novel','distinct'].map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),rows,caveat:'Pairwise equality coefficients fit on earlier two-dispute synthetic cases and extrapolated to three disputes. Regularization 4, coefficient bound 3 and witness-overlap grouping are fixed choices. Both policies preserve conditional probabilities. Evaluation includes deliberately shifted anonymous identity patterns, not sampled from fitted model. No real-world calibration or general joint distribution claim.'};
}
