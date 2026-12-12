import {buildEnvironments,summarizeEnvironments,rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {reviseVerifiedOrigins} from './cognitive-assumption-revision.mjs';
import {planResearch} from './cognitive-assumption-lookahead.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makeRobustEvaluation,omitWitnesses} from './assumption-robust-evaluation.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const MODES=['myopic','forced','lookahead'];
const CONDITIONS=['reliable','variable','novel'];
const rng=(seed)=>()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;};
export function makePlanningCases(){
 const names=['Acacia','Birchwood','Cedarwood','Dogwood','Elmwood','Firwood','Ginkgo','Hazelwood','Ironwood','Juniper','Kapok','Larch'];
 return makeRobustEvaluation().map((old,i)=>{
  const ep=structuredClone(old),subject=names[i%12],prior=ep.input.claim.subject;
  ep.id='planning_'+i;ep.input.claim.id=ep.id;ep.input.claim.subject=subject;
  for(const m of [...ep.input.initial,...ep.input.history.flatMap(p=>p.observations)])m.text=m.text.replace(prior,subject);
  return ep;
 });
}
function conditionCase(original,condition,i){
 const ep=omitWitnesses(original,condition==='reliable'?'witnessed':'eligible-omission',i);
 const table=buildEnvironments(ep.input);
 if(!table.complete)throw Error('Incomplete fixture');
 const draw=rng(711923+i*101),actual={...ep.truthOrigins};
 if(condition==='novel'){
  const [a,b]=table.ids,x='synthetic:unseen_planning_'+i+'_x',y='synthetic:unseen_planning_'+i+'_y';
  actual[a]=x;
  if(i%3!==0)actual[b]=i%3===1?x:y;
 }
 const menu=table.ids.map((id,j)=>({id,cost:condition==='reliable'?.15:[.08,.24,.4][(i+j)%3],
  availability:condition==='reliable'?1:[.35,.65,.95][(i+2*j)%3]}));
 const available=Object.fromEntries(menu.map(a=>[a.id,draw()<a.availability]));
 return {input:ep.input,actual,menu,available};
}
function execute(input,menu,actual,available,models,mode){
 let current=structuredClone(input),remaining=structuredClone(menu),cost=0,trace=[];
 for(let step=0;step<2;step++){
  const table=buildEnvironments(current),plan=planResearch(current,table,models,remaining,{budget:2-step,mode});
  if(!plan.id)break;
  const action=remaining.find(a=>a.id===plan.id);cost+=action.cost;
  remaining=remaining.filter(a=>a.id!==plan.id);
  const outcome=available[plan.id]?actual[plan.id]:null;
  trace.push({id:plan.id,estimatedValue:plan.value,cost:action.cost,available:!!outcome,outcome});
  if(outcome){
   const revision=reviseVerifiedOrigins(current,{[plan.id]:outcome});
   if(!revision.accepted)throw Error('Revision failed: '+revision.reason);
   current=revision.input;
  }
 }
 const summary=summarizeEnvironments(buildEnvironments(current));
 return {assessment:summary.assessment,complete:summary.complete,trace,cost};
}
// Offline oracle uses actual availability and identities, never exposed to planning.
function oracle(input,menu,actual,available,target){
 const view=summarizeEnvironments(buildEnvironments(input));
 let value=Number(view.assessment===target);
 for(const a of menu){
  const next=available[a.id]?resolvedInput(input,{[a.id]:actual[a.id]}):input;
  value=Math.max(value,oracle(next,menu.filter(b=>b.id!==a.id),actual,available,target)-a.cost);
 }
 return value;
}
export function evaluatePlanning(models=trainRobust(),episodes=makePlanningCases()){
 const hash=modelHash(models),rows=[];
 for(const [i,ep] of episodes.entries())for(const condition of CONDITIONS){
  const {input,actual,menu,available}=conditionCase(ep,condition,i);
  const target=rawAssessment(resolvedInput(input,actual));
  const upper=oracle(input,menu,actual,available,target);
  for(const mode of MODES){
   const r=execute(input,menu,actual,available,models,mode);
   const correct=r.assessment===target,unsupported=r.assessment!=='provenance-undetermined'&&!correct;
   rows.push({episode:ep.id,family:ep.family,condition,mode,target,...r,correct,unsupported,utility:Number(correct)-r.cost,oracle:upper});
  }
 }
 if(hash!==modelHash(models))throw Error('Model mutated');
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.mode===mode);
  return [mode,{total:r.length,correct:r.filter(x=>x.correct).length,unsupported:r.filter(x=>x.unsupported).length,
   requests:r.reduce((s,x)=>s+x.trace.length,0),unavailable:r.reduce((s,x)=>s+x.trace.filter(t=>!t.available).length,0),
   twoStep:r.filter(x=>x.trace.length===2).length,cost:r.reduce((s,x)=>s+x.cost,0),
   utility:r.reduce((s,x)=>s+x.utility,0),oracleGap:r.reduce((s,x)=>s+x.oracle-x.utility,0)}];
 }));
 return {protocol:'assumption-lookahead-v1',synthetic:true,episodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),
  byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c))])),
  paired:{lookaheadVsMyopic:rows.filter(x=>x.mode==='lookahead').reduce((s,x)=>{const y=rows.find(r=>r.mode==='myopic'&&r.episode===x.episode&&r.condition===x.condition);s.gains+=Number(x.utility>y.utility+1e-9);s.losses+=Number(x.utility<y.utility-1e-9);return s;},{gains:0,losses:0})},rows,
  caveat:'Bounded two-step model with independent product identity weights and declared query availability, no learned joint distribution. Novel outcomes are hypothetical equality classes; real revealed origins trigger full recomputation. New subjects reuse prior structural families. Target is fully corrected synthetic engine assessment, not real-world truth. Oracle knows realized availability and identities.'};
}
