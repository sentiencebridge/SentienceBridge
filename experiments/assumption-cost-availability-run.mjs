// Cost/availability intervention on the existing exact finite-world planner.
// All decisions depend only on modeled evidence and announced menu. Hidden
// origins and sampled availability are used by the simulator only.
import assert from 'node:assert/strict';
import {buildCanonical,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {executeJoint} from './assumption-canonical-joint-benchmark.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const models=trainRobust(),before=modelHash(models),episodes=makeCanonicalCases(),rows=[];
const regimes=[{name:'low',cost:[.05,.05,.05],avail:[.95,.95,.95]},{name:'asymmetric',cost:[.06,.45,.22],avail:[.95,.65,.35]},{name:'high',cost:[.40,.55,.70],avail:[.80,.60,.40]}];
function random(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
for(const [i,ep] of episodes.entries()){
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete&&t.ids.length===3);
 const actual={...ep.truthOrigins,mem_third:i%2?'synthetic:a':'synthetic:z'};
 if(i%3===1){actual[t.ids[0]]='synthetic:novel_shared';actual[t.ids[2]]='synthetic:novel_shared';}
 if(i%3===2){actual[t.ids[0]]='synthetic:novel_left';actual[t.ids[2]]='synthetic:novel_right';}
 const target=rawAssessment(resolvedInput(ep.input,actual));
 const draw=random(71391+i*199);const u=t.ids.map(()=>draw());
 for(const regime of regimes){
  const menu=t.ids.map((id,j)=>({id,cost:regime.cost[(j+i)%3],availability:regime.avail[(j+i)%3]}));
  const returned=Object.fromEntries(menu.map((a,j)=>[a.id,u[j]<a.availability]));
  const fixed=menu.map(a=>({...a,cost:.15,availability:.75}));
  for(const [arm,offered,budget] of [['fixed',fixed,2],['aware',menu,2],['one_step',menu,1]]){
   const result=executeJoint(ep.input,offered,actual,returned,models,budget,{joint:null});
   assert(result.trace.length<=budget);assert.equal(new Set(result.trace.map(a=>a.id)).size,result.trace.length);
   const cost=result.trace.reduce((s,a)=>s+menu.find(b=>b.id===a.id).cost,0);
   const correct=result.assessment===target;
   rows.push({id:ep.id,regime:regime.name,arm,correct,unsupported:!correct&&result.assessment!=='provenance-undetermined',requests:result.trace.length,cost,utility:Number(correct)-cost});
  }
 }
}
assert.equal(modelHash(models),before);
const aggregate=rs=>({total:rs.length,correct:rs.filter(r=>r.correct).length,unsupported:rs.filter(r=>r.unsupported).length,requests:rs.reduce((s,r)=>s+r.requests,0),utility:rs.reduce((s,r)=>s+r.utility,0)});
const summary={protocol:'cost-availability-intervention-v1',synthetic:true,episodes:episodes.length,regimes:Object.fromEntries(regimes.map(r=>[r.name,Object.fromEntries(['fixed','aware','one_step'].map(a=>[a,aggregate(rows.filter(x=>x.regime===r.name&&x.arm===a))]))])),caveat:'Existing synthetic cases with fixed new cost and availability regimes; paired simulator draws. Fixed comparator deliberately ignores actual menu prices/availability, one-step comparator has smaller budget. No new correlation fitting, no real-world claim.'};
console.log(JSON.stringify(summary));const dir=process.argv[2]||'/tmp/cost-availability';mkdirSync(dir,{recursive:true});writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows,null,2));
