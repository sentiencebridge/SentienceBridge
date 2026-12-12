import {mixturePrior,priorScores} from './reciprocal-prior-calibration.mjs';
import {informativePlan,observe} from './reciprocal-informative-plan.mjs';
import {publicRows,trial} from './reciprocal-proposals.mjs';
import {makeLearningPacket} from './cognitive-language-interface.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {robustWeights} from './cognitive-assumption-robust.mjs';
import {buildEnvironments} from './cognitive-assumption-environments.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
const [mode,dir]=process.argv.slice(2);assert(['export','evaluate'].includes(mode)&&dir);
mkdirSync(dir,{recursive:true});
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
const models=trainRobust(),actions=['mem_first','mem_second'];
const origins=['a','b','c','e','z'].map(x=>'synthetic:'+x);
const stances=['supports','contradicts','may support'];
function generator(seed,n,split){
 let state=seed>>>0;
 const rand=k=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return Math.floor(state/4294967296*k);};
 const result=[],seen=new Set();
 while(result.length<n){
  const config=Array.from({length:14},(_,j)=>rand(j<4?3:5));
  const sig=JSON.stringify(config);if(seen.has(sig))continue;seen.add(sig);
  const i=result.length,subject=['Alder','Birch','Cedar','Elm','Fir','Holly','Larch','Maple'][i%8];
  const claim={id:split+'_'+(i*4)+'_0',subject,object:'Method'};
  const mem=(id,o,v)=>({id,source:'synthetic:'+id,origin:origins[o],text:subject+' '+stances[v]+' method.'});
  const initial=[mem('mem_base',config[4],config[0])];
  if(config[5]%2)initial.push(mem('mem_extra',config[6],config[1]));
  const reports=[mem('mem_first',config[7],config[2]),mem('mem_second',config[8],config[3])];
  const truthOrigins=Object.fromEntries(reports.map(m=>[m.id,m.origin]));
  const witnesses=['registry-a','registry-b'];
  let ledger=emptyAttestations();
  for(const [j,m] of reports.entries()){
    const first=config[9+j],second=(first+1+config[11+j]%4)%5;
    ledger=addAttestation(ledger,{reportId:m.id,witnesses:witnesses.map((id,k)=>({id,origin:origins[k?second:first]}))},{trustedWitnesses:witnesses});
  }
  const history=reports.map((m,j)=>({observations:[{...m,origin:origins[(config[13]+j)%5]}],events:[]}));
  if(config[13]%2)history.reverse();
  const input={claim,initial,initialEvents:[],history,ledger,trustedWitnesses:witnesses};
  const packet=makeLearningPacket(input,models);assert(packet.complete&&packet.unresolvedIds.length===2);
  result.push({id:claim.id,split,stage:0,input,packet,truthOrigins,regime:initial.length===2?'two-base':'one-base',signature:sig});
 }
 return result;
}

// New simulator: response probability depends on a possible identity and
// the publicly visible receipts. Labels use privileged simulation truth only
// in the training partition. Evaluation receives candidate descriptors, not
// the hidden actual identity or sampled response.
const train=generator(150031,192,'train'),test=generator(180037,144,'test'),roots=[...train,...test];
assert(!test.some(c=>train.some(t=>t.signature===c.signature)));
// Predeclared shift: modify latent origin generation, never public inputs.
// Each of the three test groups contains 48 fresh roots.
for(const [i,c] of test.entries()){
 c.shift=['independent','witness-aligned','shared-origin'][i%3];
 if(c.shift==='witness-aligned'){
  for(const [j,id] of actions.entries()){
   const receipts=c.input.ledger.records.find(r=>r.reportId===id).witnesses;
   c.truthOrigins[id]=receipts[(Math.floor(i/3)+j)%2].origin;
  }
 }
 if(c.shift==='shared-origin')c.truthOrigins[actions[1]]=c.truthOrigins[actions[0]];
}
const tables=new Map();
function describe(c,id,w){
 const r=c.input.ledger.records.find(r=>r.reportId===id),o=w.assumptions[id],other=actions.find(a=>a!==id);
 const m=c.packet.evidence.find(e=>e.id===id);
 return [Number(r.witnesses.some(v=>v.origin===o)),Number(w.assumptions[other]===o),Number(m.declaredOrigin===o),
 Number(c.input.initial.some(v=>v.origin===o)),Number(m.excerpt.includes(' contradicts ')),Number(m.excerpt.includes(' may support ')),Number(id==='mem_second')];
}
function truthProbability(f){
 // Nonlinear response channel, chosen before fitting. Neither learner gets
 // its parameters, and no inferred likelihood changes a logical assessment.
 const [witness,shared,declared,base,opposed,modal,second]=f;
 return .12+.36*witness+.17*declared+.10*base+.10*(shared===opposed)+.08*modal+.03*second;
}
function worldData(c){
 if(tables.has(c.id))return tables.get(c.id);
 const t=buildEnvironments(c.input);assert(t.complete&&t.ids.length===2);
 const weights=Object.fromEntries(t.ids.map(id=>[id,robustWeights(c.input,t,id,models,'robust')]));
 const worlds=t.worlds.map(w=>({...w,p:t.ids.reduce((v,id)=>v*weights[id][w.assumptions[id]],1)}));
 assert(Math.abs(worlds.reduce((a,w)=>a+w.p,0)-1)<1e-9);
 const known=t.domain.slice(0,-t.ids.length),slots=t.domain.slice(-t.ids.length),aliases=new Map();
 const actual=Object.fromEntries(t.ids.map(id=>{
  const o=c.truthOrigins[id];if(known.includes(o))return [id,o];
  if(!aliases.has(o))aliases.set(o,slots[aliases.size]);return [id,aliases.get(o)];
 }));
 const target=rawAssessment(resolvedInput(c.input,c.truthOrigins)),trueWorld=worlds.find(w=>t.ids.every(id=>w.assumptions[id]===actual[id]));
 assert(trueWorld&&trueWorld.assessment===target);
 let state=(Math.imul(Number(c.id.split('_')[1])+150043,2654435761)+(c.split==='test'?71:101))>>>0;
 const draw=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;};
 const returned=Object.fromEntries(actions.map(id=>[id,draw()<truthProbability(describe(c,id,trueWorld))]));
 const data={table:t,weights,worlds,actual,target,trueWorld,returned};tables.set(c.id,data);return data;
}
const key=f=>f.join('');
function candidates(c){
 const ws=worldData(c).worlds;
 return [...new Map(actions.flatMap(id=>ws.map(w=>{const f=describe(c,id,w);return [key(f),f]}))).values()];
}
if(mode==='export'){
 const prompts=publicRows(test).map(p=>{
  const c=roots.find(c=>c.id===p.id);
  return {...p,context:{...p.context,observations:c.packet.evidence.map(e=>({id:e.id,status:e.identityStatus,verifiedOrigin:e.verifiedOrigin})),attestations:c.input.ledger.records.map(r=>({id:r.reportId,witnessOrigins:r.witnesses.filter(w=>c.input.trustedWitnesses.includes(w.id)).map(w=>w.origin)}))},candidates:candidates(c)};
 });
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(prompts));
 console.log(JSON.stringify({phase:'export',testRoots:test.length,labels:0}));
}else{
 const result=JSON.parse(readFileSync(join(dir,'likelihoods.json'),'utf8'));
 const scores=new Map(result.rows.map(r=>[r.id,r.values]));
 assert.equal(scores.size,test.length);
 // Use frozen V17 fitted values, not a second fit on this test distribution.
 const fitted={alpha:1,novelScale:.5};
 const priors={robust:{alpha:0,novelScale:1},uniform:{alpha:1,novelScale:1},fitted,blend:{alpha:.5,novelScale:.75}};
 const predictors=['ridge_symbolic','selected'];
 const arms=Object.keys(priors).flatMap(prior=>predictors.map(predictor=>prior+'_'+predictor));
 function prior(c,arm){
  const d=worldData(c),p=priors[arm.split('_')[0]];
  return mixturePrior(d.table,d.weights,p.alpha,p.novelScale);
 }
 function model(c,arm){
  const name=arm.slice(arm.indexOf('_')+1);
  return (id,w)=>{
   const p=scores.get(c.id)[key(describe(c,id,w))][name];
   assert(Number.isFinite(p)&&p>0&&p<1);return p;
  };
 }
 function scorePriors(subset){return Object.fromEntries(Object.entries(priors).map(([name,p])=>{
  const rows=subset.map(c=>{const d=worldData(c);return priorScores(d.table,mixturePrior(d.table,d.weights,p.alpha,p.novelScale),d.actual);});
  return [name,{n:rows.length,logLoss:rows.reduce((s,r)=>s+r.logLoss,0)/rows.length,brier:rows.reduce((s,r)=>s+r.brier,0)/rows.length}];
 }));}
 const priorMetrics=scorePriors(test);
 const rows=[],prediction=[];
 for(const c of test){
  const {actual,target,trueWorld,returned}=worldData(c);
  const pTrue=Object.fromEntries(actions.map(id=>[id,truthProbability(describe(c,id,trueWorld))]));
  const scenarios=[false,true].flatMap(first=>[false,true].map(second=>({outcomes:{[actions[0]]:first,[actions[1]]:second},weight:(first?pTrue[actions[0]]:1-pTrue[actions[0]])*(second?pTrue[actions[1]]:1-pTrue[actions[1]])})));
  assert(Math.abs(scenarios.reduce((s,r)=>s+r.weight,0)-1)<1e-12);
  for(const arm of arms){
   const l=model(c,arm),worlds=prior(c,arm);
   for(const id of actions){
    // Operational prediction marginalizes the unknown identities before any query.
    const marginal=worlds.reduce((s,w)=>s+w.p*l(id,w),0),conditional=l(id,trueWorld),truth=pTrue[id];
    assert(marginal>0&&marginal<1&&conditional>0&&conditional<1);
    const expectedBrier=p=>truth*(1-p)**2+(1-truth)*p**2;
    prediction.push({episode:c.id,arm,id,marginal,conditional,truth,observed:Number(returned[id]),marginalBrier:expectedBrier(marginal),conditionalBrier:expectedBrier(conditional),marginalLogLoss:-(truth*Math.log(marginal)+(1-truth)*Math.log1p(-marginal))});
   }
   for(const cost of [.15,.35])for(const scenario of scenarios){
    let ws=worlds,menu=actions.map(id=>({id,cost})),spent=0,trace=[];
    for(let k=0;k<2;k++){
     const p=informativePlan(ws,menu,2-k,l);if(!p.id)break;
     const id=p.id,success=scenario.outcomes[id],outcome=success?{kind:'success',origin:actual[id]}:{kind:'failure'};
     const prev=ws.length;ws=observe(ws,id,outcome,l).worlds;
     if(!success)assert.equal(ws.length,prev);
     assert(ws.some(w=>actions.every(a=>w.assumptions[a]===actual[a])));
     menu=menu.filter(a=>a.id!==id);spent+=cost;trace.push({id,returned:success});
    }
    const possible=[...new Set(ws.map(w=>w.assessment))],assessment=possible.length===1?possible[0]:'provenance-undetermined';
    const correct=assessment===target,unsupported=!correct&&assessment!=='provenance-undetermined';assert(!unsupported);
    rows.push({episode:c.id,shift:c.shift,arm,cost,weight:scenario.weight,correct,unsupported,utility:Number(correct)-spent,requests:trace.length,failed:trace.filter(x=>!x.returned).length,trace});
   }
  }
 }
 const weighted=(rs,fn)=>rs.reduce((s,r)=>s+r.weight*fn(r),0);
 const byEpisode=(rs,arm,id)=>weighted(rs.filter(r=>r.arm===arm&&r.episode===id),r=>r.utility)/2;
 function paired(arm){
  const ds=test.map(c=>byEpisode(rows,arm,c.id)-byEpisode(rows,'robust_ridge_symbolic',c.id));
  let state=170091;const estimates=[];
  for(let j=0;j<2000;j++){let n=0;for(let k=0;k<ds.length;k++){state=(Math.imul(state,1664525)+1013904223)>>>0;n+=ds[Math.floor(state/4294967296*ds.length)];}estimates.push(n/ds.length);}
  estimates.sort((a,b)=>a-b);return {episodes:ds.length,mean:ds.reduce((a,b)=>a+b,0)/ds.length,descriptive95:[estimates[50],estimates[1949]]};
 }
 const aggregate=rs=>({weightedTrials:weighted(rs,()=>1),expectedCorrect:weighted(rs,r=>Number(r.correct)),expectedUnsupported:weighted(rs,r=>Number(r.unsupported)),expectedRequests:weighted(rs,r=>r.requests),expectedFailed:weighted(rs,r=>r.failed),expectedUtility:weighted(rs,r=>r.utility)});
 const mean=(rs,k)=>rs.reduce((s,r)=>s+r[k],0)/rs.length;
 const summary={protocol:'reciprocal-prior-shift-v18',synthetic:true,trainRoots:train.length,testRoots:test.length,fitted,priorMetrics,byShift:Object.fromEntries(['independent','witness-aligned','shared-origin'].map(shift=>[shift,{priors:scorePriors(test.filter(c=>c.shift===shift)),arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.shift===shift))]))}])),overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),probability:Object.fromEntries(arms.map(a=>{const rs=prediction.filter(r=>r.arm===a);return [a,{n:rs.length,marginalExpectedBrier:mean(rs,'marginalBrier'),conditionalExpectedBrier:mean(rs,'conditionalBrier'),marginalExpectedLogLoss:mean(rs,'marginalLogLoss'),meanForecast:mean(rs,'marginal'),meanTrueResponse:mean(rs,'truth')}]})),paired:Object.fromEntries(arms.map(a=>[a,paired(a)])),caveat:'Frozen V17 fitted prior and V16 predictor weights, 144 fresh synthetic roots across three predeclared latent origin regimes. Blend is a new fixed comparator, not selected on test. Exact response expectation; prior and likelihood may be misspecified under shift. Witness-aligned and shared-origin regimes deliberately intervene on simulator truth, not public inputs. No real-world validation.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'expected_summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'expected_rows.json'),JSON.stringify(rows,null,2));writeFileSync(join(dir,'marginal_predictions.json'),JSON.stringify(prediction,null,2));
}
