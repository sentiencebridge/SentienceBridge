import {cases,publicRows,evaluateReciprocal,trial} from './reciprocal-proposals.mjs';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import {join} from 'node:path';
const [mode,dir]=process.argv.slice(2);
if(!dir||!['export','evaluate'].includes(mode))throw Error('Invalid arguments');
mkdirSync(dir,{recursive:true});
const cs=cases();
// Split entire episodes, never individual stages. Gate calibration cannot use training rows.
const train=cs.filter(c=>c.split==='calibration'&&Number(c.id.split('_')[1])%4!==0);
const evalCases=cs.filter(c=>!train.includes(c));
const actions=[null,'mem_first','mem_second'];

import {chooseRobust} from './cognitive-assumption-robust.mjs';
import {buildEnvironments} from './cognitive-assumption-environments.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import assert from 'node:assert/strict';
const models=trainRobust(),byId=new Map(cs.map(c=>[c.id,c]));
const scenarios=[[0,.05,.30],[0,.30,.05],[0,.15,.15],[0,.60,.60]];
function legal(c){return actions.map(id=>id===null||c.packet.unresolvedIds.includes(id));}
function values(c,cost){return actions.map((id,i)=>legal(c)[i]?trial(c,id,cost[i]).utility:null);}
function symbolic(c,cost){
 const t=buildEnvironments(c.input),p=chooseRobust(c.input,t,models,'robust-cost');
 const candidates=p.features.filter(f=>Number.isFinite(f.expectedSuccess)&&legal(c)[actions.indexOf(f.id)]);
 let best=0,v=0;
 for(const f of candidates){const i=actions.indexOf(f.id),gain=f.expectedSuccess-cost[i];if(gain>v+1e-12){v=gain;best=i;}}
 return best;
}
function pick(scores,c,cost){
 assert(scores.length===3&&scores.every(Number.isFinite));
 return [0,1,2].filter(i=>legal(c)[i]).sort((a,b)=>(scores[b]-cost[b])-(scores[a]-cost[a])||a-b)[0];
}
if(mode==='export'){
 const labels=train.map(c=>({id:c.id,utilities:actions.map((id,i)=>legal(c)[i]?Number(trial(c,id,0).correct):-1)}));
 const prompts=publicRows(cs).map(p=>{const c=byId.get(p.id);return {...p,context:{...p.context,observations:c.packet.evidence.map(e=>({id:e.id,status:e.identityStatus,verifiedOrigin:e.verifiedOrigin})),attestations:c.input.ledger.records.map(r=>({id:r.reportId,witnessOrigins:r.witnesses.filter(w=>c.input.trustedWitnesses.includes(w.id)).map(w=>w.origin)}))}};});
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(prompts));writeFileSync(join(dir,'train.json'),JSON.stringify(labels));
 console.log(JSON.stringify({phase:'export',train:train.length,gate:evalCases.filter(c=>c.split==='calibration').length,test:evalCases.filter(c=>c.split==='test').length}));
}else{
 const predictions=JSON.parse(readFileSync(join(dir,'scores.json'),'utf8'));
 assert.equal(predictions.length,evalCases.length);assert.equal(new Set(predictions.map(r=>r.id)).size,evalCases.length);
 const scores=new Map(predictions.map(r=>[r.id,r]));
 const gate=evalCases.filter(c=>c.split==='calibration'),test=evalCases.filter(c=>c.split==='test');
 // Calibrate a single positive neural advantage threshold, with stop/defer
 // always available. Selection never observes test outcomes.
 const thresholds=[null,0,.05,.1,.2,.4];
 const choice=(c,cost,threshold)=>{
  const s=scores.get(c.id).probabilities,b=symbolic(c,cost),a=pick(s,c,cost);
  return threshold!==null&&a!==b&&s[a]-cost[a]-(s[b]-cost[b])>threshold?a:b;
 };
 const cal=thresholds.map(threshold=>({threshold,gain:gate.reduce((sum,c)=>sum+scenarios.reduce((v,cost)=>v+values(c,cost)[choice(c,cost,threshold)]-values(c,cost)[symbolic(c,cost)],0),0)})).sort((a,b)=>b.gain-a.gain||(b.threshold===null?Infinity:b.threshold)-(a.threshold===null?Infinity:a.threshold));
 const threshold=cal[0].threshold,rows=[];
 if(threshold===null)for(const c of test)for(const cost of scenarios)assert.equal(choice(c,cost,threshold),symbolic(c,cost));
 for(const c of test)for(const [scenario,cost] of scenarios.entries()){
  const s=scores.get(c.id),u=values(c,cost),base=symbolic(c,cost),oracle=Math.max(...u.filter(x=>x!==null));
  const picks={fixed_symbolic:actions.indexOf(c.packet.nextResearch?.reportId??null),cost_symbolic:base,prior_utility:pick(s.prior,c,cost),success_head:pick(s.probabilities,c,cost),gated:choice(c,cost,threshold)};
  for(const [arm,i] of Object.entries(picks)){
   assert(legal(c)[i]);const r=trial(c,actions[i],cost[i]);
   rows.push({id:c.id,scenario,arm,action:actions[i],...r,regret:oracle-r.utility,override:i!==base});
  }
 }
 const aggregate=rs=>({total:rs.length,correct:rs.filter(r=>r.correct).length,unsupported:rs.filter(r=>r.unsupported).length,requests:rs.filter(r=>r.action!==null).length,utility:rs.reduce((s,r)=>s+r.utility,0),regret:rs.reduce((s,r)=>s+r.regret,0),overrides:rs.filter(r=>r.override).length});
 const arms=['fixed_symbolic','cost_symbolic','prior_utility','success_head','gated'];
 const probabilityRows=[];
 for(const c of test){const t=buildEnvironments(c.input),p=chooseRobust(c.input,t,models,'robust-cost');const u=values(c,[0,0,0]),s=scores.get(c.id);const reference=[Number(p.reason==='already-invariant-or-unavailable'),0,0];for(const f of p.features){const i=actions.indexOf(f.id);if(i>0&&Number.isFinite(f.expectedSuccess))reference[i]=f.expectedSuccess;else if(i>0&&reference[0]===1)reference[i]=1;}for(let i=0;i<3;i++)if(u[i]!==null)probabilityRows.push({id:c.id,action:actions[i],truth:u[i],symbolic:reference[i],neural:s.probabilities[i],prior:s.prior[i]});}
 const probabilityAudit=Object.fromEntries(['symbolic','neural','prior'].map(k=>[k,{n:probabilityRows.length,brier:probabilityRows.reduce((sum,r)=>sum+(r[k]-r.truth)**2,0)/probabilityRows.length,byAction:actions.map(action=>{const rs=probabilityRows.filter(r=>r.action===action);return {action,n:rs.length,meanPrediction:rs.reduce((s,r)=>s+r[k],0)/rs.length,observed:rs.reduce((s,r)=>s+r.truth,0)/rs.length,brier:rs.reduce((s,r)=>s+(r[k]-r.truth)**2,0)/rs.length};})}]));
 const summary={protocol:'reciprocal-cost-v6-audit',probabilityAudit,synthetic:true,threshold,cal,overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),byCost:scenarios.map((cost,i)=>({cost,arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.scenario===i))]))})),caveat:'Read-only reanalysis of V5 predictions. Explicit null abstention, action-level Brier diagnostics, same previously examined synthetic test cases. Symbolic probability represents modeled invariance, not verified real-world correctness. No new training or production updates.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows,null,2));
}
