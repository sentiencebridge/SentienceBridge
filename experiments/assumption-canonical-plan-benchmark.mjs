import {buildCanonical,canonicalAssignment,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {planCanonical,weightedCanonical} from './cognitive-assumption-canonical-plan.mjs';
import {robustWeights} from './cognitive-assumption-robust.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
// Independent concrete reference: evaluate all finite named and anonymous
// assignments, then condition on literal observed origins.
export function referencePlan(input,t,models,menu,budget){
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
 return solve(worlds,menu,budget);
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
function oracle(input,menu,actual,returned,target,budget){
 let v=Number(summarizeCanonical(buildCanonical(input,{limit:1024})).assessment===target);
 if(!budget)return v;
 for(const a of menu){
  const next=returned[a.id]?resolvedInput(input,{[a.id]:actual[a.id]}):input;
  v=Math.max(v,oracle(next,menu.filter(b=>b.id!==a.id),actual,returned,target,budget-1)-a.cost);
 }
 return v;
}
export function evaluateCanonicalPlan(models=trainRobust(),episodes=makeCanonicalCases(),{bruteEvery=12}={}){
 const hash=modelHash(models),rows=[];let exactComparisons=0,actionComparisons=0,canonicalWorlds=0,cartesianWorlds=0,maxError=0;
 for(const [i,ep] of episodes.entries()){
  const before=JSON.stringify(ep.input),t=buildCanonical(ep.input,{limit:1024});
  const w=weightedCanonical(ep.input,t,models),menu=menuFor(t,i);
  canonicalWorlds+=w.length;cartesianWorlds+=t.cartesianCount;
  if(i%bruteEvery===0)for(const budget of [1,2,3]){
   const a=planCanonical(ep.input,t,models,menu,{budget}),b=referencePlan(ep.input,t,models,menu,budget);
   maxError=Math.max(maxError,Math.abs(a.value-b.value));exactComparisons++;
   if(Math.abs(a.value-b.value)>1e-9||Boolean(a.id)!==Boolean(b.id))throw Error('Planning value mismatch');
   for(const x of a.actions){
    const y=b.actions.find(q=>q.id===x.id);actionComparisons++;
    if(!y||Math.abs(x.expected-y.expected)>1e-9)throw Error('Action value mismatch');
   }
  }
  for(const condition of ['named','novel']){
   const actual={...ep.truthOrigins,mem_third:i%2?'synthetic:a':'synthetic:z'};
   if(condition==='novel'){
    actual[t.ids[0]]='synthetic:revealed_x';actual[t.ids[2]]=i%2?'synthetic:revealed_x':'synthetic:revealed_y';
   }
   const draw=rng((Math.imul(i+77219,2654435761))>>>0);for(let j=0;j<4;j++)draw();
   const returned=Object.fromEntries(menu.map(a=>[a.id,draw()<a.availability]));
   const target=rawAssessment(resolvedInput(ep.input,actual)),upper=oracle(ep.input,menu,actual,returned,target,3);
   for(const [name,budget,mode] of [['myopic',3,'myopic'],['two-step',2,'lookahead'],['three-step',3,'lookahead']]){
    const r=execute(ep.input,menu,actual,returned,models,budget,mode),correct=r.assessment===target;
    rows.push({episode:ep.id,condition,mode:name,...r,target,correct,unsupported:r.assessment!=='provenance-undetermined'&&!correct,utility:Number(correct)-r.cost,oracle:upper});
   }
  }
  if(JSON.stringify(ep.input)!==before)throw Error('Input mutated');
 }
 if(hash!==modelHash(models))throw Error('Model mutated');
 const aggregate=rs=>Object.fromEntries(['myopic','two-step','three-step'].map(mode=>{
  const r=rs.filter(x=>x.mode===mode);return [mode,{total:r.length,correct:r.filter(x=>x.correct).length,unsupported:r.filter(x=>x.unsupported).length,requests:r.reduce((s,x)=>s+x.trace.length,0),cost:r.reduce((s,x)=>s+x.cost,0),utility:r.reduce((s,x)=>s+x.utility,0),oracleGap:r.reduce((s,x)=>s+x.oracle-x.utility,0)}];
 }));
 return {protocol:'canonical-research-plan-v1',synthetic:true,scenarios:episodes.length,evalRuns:rows.length,canonicalWorlds,cartesianWorlds,exactComparisons,actionComparisons,maxError,overall:aggregate(rows),byCondition:Object.fromEntries(['named','novel'].map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),rows,caveat:'Independent finite exchangeable slot priors; no learned joint identity distribution. Reference compares actual Cartesian planning at initial state only. Execution replans after observed identity and recalculates priors, not exact posterior preservation. Oracle sees realized answers and availability and has three requests. Synthetic cases only.'};
}
