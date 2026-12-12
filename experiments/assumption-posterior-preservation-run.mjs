import {executeJoint} from './assumption-canonical-joint-benchmark.mjs';
import assert from 'node:assert/strict';
import {buildCanonical,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {planJoint} from './cognitive-assumption-joint.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
export function executeMatched(input,menu,actual,returned,models,budget,mode){
 let current=structuredClone(input),remaining=structuredClone(menu),trace=[];
 for(let step=0;step<budget;step++){
  const t=buildCanonical(current,{limit:1024});assert(t.complete);
  const p=planJoint(current,t,models,remaining,{budget:budget-step,mode});
  if(!p.id)break;
  const a=remaining.find(a=>a.id===p.id);assert(a);
  trace.push({id:a.id,cost:a.cost,returned:returned[a.id]});
  remaining=remaining.filter(a=>a.id!==p.id);
  if(returned[a.id])current=resolvedInput(current,{[a.id]:actual[a.id]});
 }
 return {assessment:summarizeCanonical(buildCanonical(current,{limit:1024})).assessment,trace};
}
export function evaluate(){
 const models=trainRobust(),hash=modelHash(models),rows=[];
 const regimes=[{name:'low',cost:[.05,.05,.05],avail:[.95,.95,.95]},{name:'asymmetric',cost:[.06,.45,.22],avail:[.95,.65,.35]},{name:'high',cost:[.40,.55,.70],avail:[.80,.60,.40]}];
 for(const [i,ep] of makeCanonicalCases().entries()){
  const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===3);
  const actual={...ep.truthOrigins,mem_third:i%2?'synthetic:a':'synthetic:z'};
  if(i%3===1){actual[t.ids[0]]='synthetic:novel_shared';actual[t.ids[2]]='synthetic:novel_shared';}
  if(i%3===2){actual[t.ids[0]]='synthetic:novel_left';actual[t.ids[2]]='synthetic:novel_right';}
  const target=rawAssessment(resolvedInput(ep.input,actual));
  for(const regime of regimes){
   const menu=t.ids.map((id,j)=>({id,cost:regime.cost[(j+i)%3],availability:regime.avail[(j+i)%3]}));
   for(const mode of ['rebuild','preserved']){
    let utility=0,correct=0,requests=0,mass=0;
    for(let mask=0;mask<8;mask++){
     const returned=Object.fromEntries(menu.map((a,j)=>[a.id,Boolean(mask&(1<<j))]));
     const weight=menu.reduce((p,a)=>p*(returned[a.id]?a.availability:1-a.availability),1);
     const budget=3;
     const r=mode==='rebuild'?executeMatched(ep.input,menu,actual,returned,models,budget,'lookahead'):executeJoint(ep.input,menu,actual,returned,models,budget,{joint:null});
     assert(r.trace.length<=budget&&new Set(r.trace.map(a=>a.id)).size===r.trace.length);
     assert(r.assessment===target||r.assessment==='provenance-undetermined');
     const hit=Number(r.assessment===target);
     utility+=weight*(hit-r.trace.reduce((s,a)=>s+a.cost,0));correct+=weight*hit;requests+=weight*r.trace.length;mass+=weight;
    }
    assert(Math.abs(mass-1)<1e-10);rows.push({id:ep.id,regime:regime.name,mode,utility,correct,requests});
   }
  }
 }
 assert.equal(hash,modelHash(models));
 const aggregate=rs=>({total:rs.length,utility:rs.reduce((s,r)=>s+r.utility,0),expectedCorrect:rs.reduce((s,r)=>s+r.correct,0),expectedRequests:rs.reduce((s,r)=>s+r.requests,0),unsupported:0});
 return {protocol:'posterior-preservation-comparison-v1',summary:Object.fromEntries(regimes.map(r=>[r.name,Object.fromEntries(['rebuild','preserved'].map(mode=>[mode,aggregate(rows.filter(x=>x.regime===r.name&&x.mode===mode))]))])),rows,caveat:'Earlier synthetic canonical cases and exact availability patterns; matched three-query budget and menu. Compare prior rebuilding after observations to execution of the original contingent posterior policy. Sound assessments rebuilt in both arms; no independent replication or deployment.'};
}
if(process.argv[2]){const r=evaluate();mkdirSync(process.argv[2],{recursive:true});writeFileSync(join(process.argv[2],'summary.json'),JSON.stringify(r,null,2));console.log(JSON.stringify({...r,rows:undefined}));}
