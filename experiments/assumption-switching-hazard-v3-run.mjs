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
import {GRID,uniform,predictiveMean,predictive,update,policyIndex,traceLikelihood} from './cognitive-availability-filter.mjs';
const models=trainRobust(),before=modelHash(models),cases=makeCanonicalCases();
function random(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
const rng=random(914051);
function maskKey(menu,returns){return menu.map(a=>Number(returns[a.id])).join('');}
const prepared=[];
for(const [i,ep] of cases.entries()){
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===3);
 const domain=[...t.named,'synthetic:fresh_a','synthetic:fresh_b','synthetic:fresh_c'];
 const actual=Object.fromEntries(t.ids.map(id=>[id,domain[Math.floor(rng()*domain.length)]]));
 const target=rawAssessment(resolvedInput(ep.input,actual));
 // New seeded identities and asymmetric costs. Known marginal return rates,
 // unknown dependence. No observation is permitted to remove possible worlds.
 const menu=t.ids.map((id,j)=>({id,cost:[.025,.11,.21][(i+j)%3],availability:[.85,.65,.45][(i+2*j)%3]}));
 const worlds=weightedCanonical(ep.input,t,models);
 const masks=availabilityMasks(menu,0);
 const policies=GRID.map(rho=>planCorrelated(worlds,t.named,menu,rho,3));
 const outcomes=policies.map(plan=>Object.fromEntries(masks.map(m=>{
  const r=execute(ep.input,t,plan,menu,actual,m.returns);
  assert(r.assessment===target||r.assessment==='provenance-undetermined');
  const correct=Number(r.assessment===target);
  return [maskKey(menu,m.returns),{trace:r.trace,utility:correct-r.trace.reduce((s,a)=>s+a.cost,0),correct}];
 })));
 prepared.push({id:ep.id,menu,outcomes});
 if((i+1)%12===0)console.log(JSON.stringify({prepared:i+1,total:cases.length}));
}
assert.equal(modelHash(models),before);
// Common random numbers: every arm sees the same exogenous response mask,
// but a learner is given ONLY its own selected action trace afterward.
// The full mask is retained in this evaluator, never in a policy's inputs.
const regimes={
 stable_low:()=>0,
 stable_high:()=>.95,
 switch_up:t=>t<72?0:.95,
 switch_down:t=>t<72?.95:0,
 alternating:t=>Math.floor(t/24)%2?.95:0,
 gradual:t=>t<72?.95*t/71:.95*(143-t)/71
};
const arms=['independent','hedged','strong','stationary_bayes','reset_bayes','mixture_bayes','switching_bayes','slow_switch_bayes','fast_switch_bayes','oracle_grid'];
const hazards=[0,.02,.1,.25];
function mixForecast(filters,weights){return GRID.map((_,i)=>filters.reduce((sum,f,j)=>sum+weights[j]*f[i],0));}
const rows=[];
for(const [regime,rhoAt] of Object.entries(regimes))for(let seed=0;seed<12;seed++){
 const draw=random(914071+seed*104729),order=[];
 for(let cycle=0;cycle<2;cycle++){
  const indices=prepared.map((_,i)=>i);
  for(let i=indices.length-1;i>0;i--){const j=Math.floor(draw()*(i+1));[indices[i],indices[j]]=[indices[j],indices[i]];}
  order.push(...indices);
 }
 const states=Object.fromEntries(arms.map(arm=>[arm,uniform()]));
 let ensembles=Object.fromEntries(['mixture_bayes','switching_bayes','slow_switch_bayes','fast_switch_bayes'].map(a=>[a,{filters:hazards.map(()=>uniform()),weights:hazards.map(()=>1/hazards.length)}]));
 for(const [step,index] of order.entries()){
  const c=prepared[index],rho=rhoAt(step),masks=availabilityMasks(c.menu,rho);
  let u=draw();const selected=masks.find(m=>(u-=m.p)<=0)??masks.at(-1);
  const key=maskKey(c.menu,selected.returns);
  // Exact current-episode utility for each policy, used for an explicitly
  // privileged hindsight reference only. Learners never consume these scores.
  const values=c.outcomes.map(out=>masks.reduce((s,m)=>s+m.p*out[maskKey(c.menu,m.returns)].utility,0));
  const oracle=values.reduce((best,v,i)=>v>values[best]?i:best,0);
  for(const arm of arms){
   const ensemble=ensembles[arm];
   // A small transition probability lets a previously disfavored hazard recover.
   // Transport the joint posterior over hazard and rho, not merely its marginals.
   const share=({switching_bayes:.05,slow_switch_bayes:.01,fast_switch_bayes:.2})[arm]??0;
   const forecastWeights=ensemble?ensemble.weights.map(w=>(1-share)*w+share/hazards.length):null;
   const forecasts=ensemble?ensemble.filters.map((f,j)=>{
     const mixed=GRID.map((_,i)=>ensemble.filters.reduce((sum,g,k)=>sum+g[i]*ensemble.weights[k]*((j===k?1-share:0)+share/hazards.length),0)/forecastWeights[j]);
     return predictive(mixed,hazards[j]);
   }):null;
   const weights=forecasts?mixForecast(forecasts,forecastWeights):predictive(states[arm],arm==='reset_bayes'?.1:0);
   const ix=arm==='independent'?0:arm==='hedged'?2:arm==='strong'?4:arm==='oracle_grid'?oracle:policyIndex(weights);
   const r=c.outcomes[ix][key];
   const prediction=arm.endsWith('bayes')?predictiveMean(weights):GRID[ix];
   rows.push({regime,seed,step,root:c.id,arm,rho,assumed:GRID[ix],prediction,expectedUtility:values[ix],utility:r.utility,correct:r.correct,requests:r.trace.length,observed:r.trace.map(({id,returned})=>({id,returned})),regret:values[oracle]-values[ix]});
   if(ensemble){
    const likelihoods=GRID.map(rho=>traceLikelihood(c.menu,rho,r.trace));
    ensemble.weights=forecastWeights.map((w,j)=>w*forecasts[j].reduce((sum,p,i)=>sum+p*likelihoods[i],0));
    const z=ensemble.weights.reduce((a,b)=>a+b,0);assert(z>0);ensemble.weights=ensemble.weights.map(w=>w/z);
    ensemble.filters=forecasts.map(f=>update(f,c.menu,r.trace));
   }else if(arm.endsWith('bayes'))states[arm]=update(weights,c.menu,r.trace);
  }
 }
}
function stats(rs){const n=rs.length;return {episodes:n,expectedUtility:rs.reduce((s,r)=>s+r.expectedUtility,0)/n,realizedUtility:rs.reduce((s,r)=>s+r.utility,0)/n,meanOracleRegret:rs.reduce((s,r)=>s+r.regret,0)/n,rhoMSE:rs.reduce((s,r)=>s+(r.prediction-r.rho)**2,0)/n,meanRequests:rs.reduce((s,r)=>s+r.requests,0)/n,meanPrediction:rs.reduce((s,r)=>s+r.prediction,0)/n,unsupported:0};}
const summary=Object.fromEntries(Object.keys(regimes).map(regime=>[regime,Object.fromEntries(arms.map(arm=>{const rs=rows.filter(r=>r.regime===regime&&r.arm===arm);return [arm,{all:stats(rs),afterSwitch:stats(rs.filter(r=>r.step>=72)),last24:stats(rs.filter(r=>r.step>=120))}];}))]));
const report={protocol:'availability-switching-hazard-v3',roots:prepared.length,streamsPerRegime:12,episodesPerStream:144,grid:GRID,resetHazard:.1,hazards,hazardSwitchProbabilities:[.01,.05,.2],summary,caveat:'Reuses 72 existing synthetic structural roots with fresh seeded identities and response masks; adds a gradual-change regime and three fixed-share rates. Comparisons exploratory, not a new independent structural benchmark; each stream permutes them twice. Bayesian updates use only selected actions and their observed returns, marginalizing unqueried sources. Common masks across arms; no true rho provided to learners. Oracle is privileged best grid policy per root, not achievable online. Fixed marginal probabilities, within-episode shared-outage mixture, abrupt changes between episodes, grid rounding and fixed candidate reset rates and online likelihood-weighted mixture chosen before results; adds a fixed-share Markov transition between hazard candidates; not a general online change-point algorithm or real-world deployment.'};
const dir=process.argv[2];mkdirSync(dir,{recursive:true});writeFileSync(join(dir,'summary.json'),JSON.stringify(report,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows));console.log(JSON.stringify(report));
