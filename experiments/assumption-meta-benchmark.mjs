import {buildEnvironments,summarizeEnvironments,rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {reviseVerifiedOrigins} from './cognitive-assumption-revision.mjs';
import {planResearch} from './cognitive-assumption-lookahead.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makePlanningCases} from './assumption-lookahead-benchmark.mjs';
import {emptyAvailability,observeAvailability,freezeAvailability,estimateAvailability} from './cognitive-assumption-availability.mjs';
import {emptyAdaptation,predictAdaptive,observeAdaptive} from './cognitive-assumption-adaptation.mjs';
import {emptyMeta,expertForecast,observeMeta} from './cognitive-assumption-meta.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const MODES=['declared','frozen','recent-blend','meta-global','meta-channel'],CONDITIONS=['stable','reversed','degraded','recovered','reversed','recovered'];
const isMeta=m=>m.startsWith('meta-');
const predict=(base,state,channel,p,mode)=>isMeta(mode)?expertForecast(base,state,channel,p,mode).prediction:predictAdaptive(base,state,channel,p,mode);
const CHANNELS=['direct','optimistic','understated'],LEVELS=[.35,.65,.95];
const rng=seed=>()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;};
function rate(channel,p,condition){
 let stable=channel==='direct'?p:channel==='optimistic'?.45*p:Math.min(.99,p+.25);
 if(condition==='degraded')return .65*stable;
 if(condition==='reversed')return channel==='optimistic'?Math.min(.99,p+.25):channel==='understated'?.45*p:p;
 return stable;
}
function trainAvailability(){
 const model=emptyAvailability(),draw=rng(881123);
 for(const channel of CHANNELS)for(const availability of LEVELS)for(let n=0;n<60;n++)
  observeAvailability(model,{channel,availability,returned:draw()<rate(channel,availability,'stable')});
 return freezeAvailability(model);
}
function run(input,menu,actual,returned,models,availabilityModel,adaptation,mode){
 let current=structuredClone(input),remaining=structuredClone(menu),cost=0,trace=[];
 for(let step=0;step<2;step++){
  const t=buildEnvironments(current);
  const calibrated=remaining.map(a=>({...a,availability:predict(availabilityModel,adaptation,a.channel,a.availability,mode)}));
  const plan=planResearch(current,t,models,calibrated,{budget:2-step,mode:'lookahead'});
  if(!plan.id)break;
  const action=remaining.find(a=>a.id===plan.id);cost+=action.cost;
  remaining=remaining.filter(a=>a.id!==action.id);
  trace.push({id:action.id,channel:action.channel,declared:action.availability,predicted:calibrated.find(a=>a.id===action.id).availability,returned:returned[action.id],cost:action.cost,value:plan.value});
  if(isMeta(mode))observeMeta(availabilityModel,adaptation,action,returned[action.id],mode);
  else if(!['declared','frozen'].includes(mode))observeAdaptive(availabilityModel,adaptation,action,returned[action.id],mode);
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
export function evaluateMeta(models=trainRobust(),am=trainAvailability(),episodes=makePlanningCases(),{repeats=2}={}){
 if(!Number.isInteger(repeats)||repeats<1||repeats>3)throw Error('Invalid repeats');
 const hash=modelHash({models,am}),rows=[],probabilities=[],states=Object.fromEntries(MODES.map(m=>[m,isMeta(m)?emptyMeta():emptyAdaptation()]));
 let clock=0;
 for(const [k,condition] of CONDITIONS.entries())for(let repeat=0;repeat<repeats;repeat++){
  const order=episodes.map((_,i)=>i),shuffle=rng(932871+k*11239+repeat*337);
  for(let i=order.length-1;i>0;i--){const j=Math.floor(shuffle()*(i+1));[order[i],order[j]]=[order[j],order[i]];}
  for(const i of order){
  const ep=episodes[i],table=buildEnvironments(ep.input);
  const draw=rng((Math.imul(1071911+i*137+k*1031+repeat*9127,2654435761))>>>0);
  for(let n=0;n<4;n++)draw();
  clock++;
  const menu=table.ids.map((id,j)=>({id,channel:CHANNELS[(i+2*j)%3],availability:LEVELS[(Math.floor(i/3)+j)%3],cost:[.08,.24,.4][(i+j+1)%3]}));
  const returned=Object.fromEntries(menu.map(a=>[a.id,draw()<rate(a.channel,a.availability,condition)]));
  const actual=ep.truthOrigins,target=rawAssessment(resolvedInput(ep.input,actual)),upper=oracle(ep.input,menu,actual,returned,target);
  for(const mode of MODES){
   for(const a of menu){
    const predicted=predict(am,states[mode],a.channel,a.availability,mode);
    probabilities.push({episode:ep.id,clock,repeat,block:k,condition,mode,id:a.id,predicted,returned:returned[a.id],brier:(predicted-Number(returned[a.id]))**2});
   }
   const r=run(ep.input,menu,actual,returned,models,am,states[mode],mode),correct=r.assessment===target;
   rows.push({episode:ep.id,clock,repeat,block:k,condition,mode,target,...r,correct,unsupported:r.assessment!=='provenance-undetermined'&&!correct,utility:Number(correct)-r.cost,oracle:upper});
  }
 }}
 if(hash!==modelHash({models,am}))throw Error('Frozen model mutated');
 const aggregate=(rs,ps)=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.mode===mode),p=ps.filter(x=>x.mode===mode);
  return [mode,{total:r.length,correct:r.filter(x=>x.correct).length,unsupported:r.filter(x=>x.unsupported).length,
   requests:r.reduce((s,x)=>s+x.trace.length,0),unavailable:r.reduce((s,x)=>s+x.trace.filter(t=>!t.returned).length,0),
   cost:r.reduce((s,x)=>s+x.cost,0),utility:r.reduce((s,x)=>s+x.utility,0),oracleGap:r.reduce((s,x)=>s+x.oracle-x.utility,0),
   meanBrier:p.reduce((s,x)=>s+x.brier,0)/Math.max(1,p.length)}];
 }));
 return {protocol:'assumption-meta-v1',synthetic:true,trainingObservations:am.observations,evalRuns:rows.length,overall:aggregate(rows,probabilities),
 byCondition:Object.fromEntries([...new Set(CONDITIONS)].map(c=>[c,aggregate(rows.filter(r=>r.condition===c),probabilities.filter(p=>p.condition===c))])),
 byBlock:Object.fromEntries(CONDITIONS.map((c,k)=>[k+'_'+c,aggregate(rows.filter(r=>r.block===k),probabilities.filter(p=>p.block===k))])),
 finalStates:states,
 rows,probabilities,caveat:'Six chronological blocks with repeated reversals and recovery, new outcome seeds, reused structural fixtures. Meta policies mix five experts by discounted observed Brier loss with positive weight floor. Fixed decay .9, temperature 2, floor .1 are design choices. Each policy updates only from attempted queries, and all-menu calibration is offline. No oracle or regime information enters prediction. No real-world validation.'};
}
