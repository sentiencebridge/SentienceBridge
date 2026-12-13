import {buildEnvironments,summarizeEnvironments,rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {reviseVerifiedOrigins} from './cognitive-assumption-revision.mjs';
import {planResearch} from './cognitive-assumption-lookahead.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makePlanningCases} from './assumption-lookahead-benchmark.mjs';
import {emptyAvailability,observeAvailability,freezeAvailability,estimateAvailability} from './cognitive-assumption-availability.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const MODES=['declared','learned','conservative'],CONDITIONS=['stable','degraded','reversed'];
const CHANNELS=['direct','optimistic','understated'],LEVELS=[.35,.65,.95];
const rng=seed=>()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;};
function rate(channel,p,condition){
 let stable=channel==='direct'?p:channel==='optimistic'?.45*p:Math.min(.99,p+.25);
 if(condition==='degraded')return .65*stable;
 if(condition==='reversed')return channel==='optimistic'?Math.min(.99,p+.25):channel==='understated'?.45*p:p;
 return stable;
}
export function trainAvailability(){
 const model=emptyAvailability(),draw=rng(881123);
 for(const channel of CHANNELS)for(const availability of LEVELS)for(let n=0;n<60;n++)
  observeAvailability(model,{channel,availability,returned:draw()<rate(channel,availability,'stable')});
 return freezeAvailability(model);
}
function run(input,menu,actual,returned,models,availabilityModel,mode){
 let current=structuredClone(input),remaining=structuredClone(menu),cost=0,trace=[];
 for(let step=0;step<2;step++){
  const t=buildEnvironments(current);
  const calibrated=remaining.map(a=>({...a,availability:estimateAvailability(availabilityModel,a.channel,a.availability,mode)}));
  const plan=planResearch(current,t,models,calibrated,{budget:2-step,mode:'lookahead'});
  if(!plan.id)break;
  const action=remaining.find(a=>a.id===plan.id);cost+=action.cost;
  remaining=remaining.filter(a=>a.id!==action.id);
  trace.push({id:action.id,channel:action.channel,predicted:calibrated.find(a=>a.id===action.id).availability,returned:returned[action.id],cost:action.cost,value:plan.value});
  if(returned[action.id]){
   const revision=reviseVerifiedOrigins(current,{[action.id]:actual[action.id]});
   if(!revision.accepted)throw Error(revision.reason);
   current=revision.input;
  }
 }
 return {assessment:summarizeEnvironments(buildEnvironments(current)).assessment,cost,trace};
}
function oracle(input,menu,actual,returned,target){
 let value=Number(summarizeEnvironments(buildEnvironments(input)).assessment===target);
 for(const a of menu){
  const next=returned[a.id]?resolvedInput(input,{[a.id]:actual[a.id]}):input;
  value=Math.max(value,oracle(next,menu.filter(b=>b.id!==a.id),actual,returned,target)-a.cost);
 }
 return value;
}
export function evaluateAvailability(models=trainRobust(),am=trainAvailability(),episodes=makePlanningCases()){
 const hash=modelHash({models,am}),rows=[],probabilities=[];
 for(const [i,ep] of episodes.entries())for(const [k,condition] of CONDITIONS.entries()){
  const table=buildEnvironments(ep.input),draw=rng(991911+i*137+k*1031);
  const menu=table.ids.map((id,j)=>({id,channel:CHANNELS[(i+2*j)%3],availability:LEVELS[(Math.floor(i/3)+j)%3],cost:[.08,.24,.4][(i+j+1)%3]}));
  const returned=Object.fromEntries(menu.map(a=>[a.id,draw()<rate(a.channel,a.availability,condition)]));
  const actual=ep.truthOrigins,target=rawAssessment(resolvedInput(ep.input,actual)),upper=oracle(ep.input,menu,actual,returned,target);
  for(const mode of MODES){
   for(const a of menu){
    const predicted=estimateAvailability(am,a.channel,a.availability,mode);
    probabilities.push({episode:ep.id,condition,mode,id:a.id,predicted,returned:returned[a.id],brier:(predicted-Number(returned[a.id]))**2});
   }
   const r=run(ep.input,menu,actual,returned,models,am,mode),correct=r.assessment===target;
   rows.push({episode:ep.id,condition,mode,target,...r,correct,unsupported:r.assessment!=='provenance-undetermined'&&!correct,utility:Number(correct)-r.cost,oracle:upper});
  }
 }
 if(hash!==modelHash({models,am}))throw Error('Frozen model mutated');
 const aggregate=(rs,ps)=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.mode===mode),p=ps.filter(x=>x.mode===mode);
  return [mode,{total:r.length,correct:r.filter(x=>x.correct).length,unsupported:r.filter(x=>x.unsupported).length,
   requests:r.reduce((s,x)=>s+x.trace.length,0),unavailable:r.reduce((s,x)=>s+x.trace.filter(t=>!t.returned).length,0),
   cost:r.reduce((s,x)=>s+x.cost,0),utility:r.reduce((s,x)=>s+x.utility,0),oracleGap:r.reduce((s,x)=>s+x.oracle-x.utility,0),
   meanBrier:p.reduce((s,x)=>s+x.brier,0)/Math.max(1,p.length)}];
 }));
 return {protocol:'assumption-availability-v1',synthetic:true,trainingObservations:am.observations,evalRuns:rows.length,overall:aggregate(rows,probabilities),
 byCondition:Object.fromEntries(CONDITIONS.map(c=>[c,aggregate(rows.filter(r=>r.condition===c),probabilities.filter(p=>p.condition===c))])),
 rows,probabilities,caveat:'Synthetic known channel classes and announced probabilities. Independent simulated training outcomes; evaluation reuses structural reasoning cases with separate random outcomes. True return probabilities and realized availability are hidden from policy. Conservative estimates use one posterior standard deviation below mean, not a coverage guarantee. Oracle sees actual outcomes. No real-world calibration.'};
}
