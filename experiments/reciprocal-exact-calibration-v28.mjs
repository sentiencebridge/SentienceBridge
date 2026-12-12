import {countWeights} from './reciprocal-calibration-counts.mjs';
import {betaAccuracy} from './reciprocal-verifier-calibration.mjs';
import {sharedStatusWorlds,openProbability} from './reciprocal-shared-status.mjs';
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
// Counterfactual pairs share evidence and hidden source identities.
// Only the public service-status sentence changes. Test templates never occur in fitting.
const training=generator(230031,192,'train'),testing=generator(230037,120,'test');
assert(!testing.some(c=>training.some(t=>t.signature===c.signature)));
// Balanced pairs with distinct held-out composition and wording.
// Each template is ordered [registry available, registry unavailable].
const templates={
 train:[
 ['The registry is open and the archive is closed.','The registry is closed and the archive is open.'],
 ['The archive is closed and the registry is open.','The archive is open and the registry is closed.'],
 ['The registry is available but the archive is unavailable.','The registry is unavailable but the archive is available.'],
 ['The archive is unavailable but the registry is available.','The archive is available but the registry is unavailable.'],
 ['The registry can respond; the archive cannot respond.','The registry cannot respond; the archive can respond.'],
 ['The archive cannot respond; the registry can respond.','The archive can respond; the registry cannot respond.'],
 ['The registry is online while the archive is offline.','The registry is offline while the archive is online.'],
 ['The archive is offline while the registry is online.','The archive is online while the registry is offline.'],
 ['The registry is not closed; the archive is closed.','The registry is closed; the archive is not closed.'],
 ['The archive is not open; the registry is open.','The archive is open; the registry is not open.'],
 ['Only the registry is operating; the archive is not operating.','Only the archive is operating; the registry is not operating.'],
 ['Requests to the registry work. Requests to the archive fail.','Requests to the registry fail. Requests to the archive work.']],
 test:[
 ['The registry remains open even though the archive is closed.','The archive remains open even though the registry is closed.'],
 ['The registry can be reached, whereas the archive cannot.','The archive can be reached, whereas the registry cannot.'],
 ['The archive is not online, but the registry is.','The registry is not online, but the archive is.'],
 ['The registry is accepting requests; the archive has stopped.','The archive is accepting requests; the registry has stopped.'],
 ['Unlike the archive, the registry is functioning.','Unlike the registry, the archive is functioning.'],
 ['No response from the archive; the registry responds.','No response from the registry; the archive responds.']]

};
function pair(cs,split){
 return cs.flatMap((c,i)=>[0,1].map(open=>({...c,id:c.id+'_'+((open+i)%2),cue:templates[split][i%templates[split].length][open?0:1],open,template:i%templates[split].length,root:c.id})));
}
const train=pair(training,'train'),test=pair(testing,'test'),roots=[...train,...test];
assert(templates.train.flat().every(t=>!templates.test.flat().includes(t)));
assert(new Set(roots.map(c=>c.id)).size===roots.length);
const tables=new Map();
function describe(c,id,w){
 const r=c.input.ledger.records.find(r=>r.reportId===id),o=w.assumptions[id],other=actions.find(a=>a!==id);
 const m=c.packet.evidence.find(e=>e.id===id);
 return [Number(r.witnesses.some(v=>v.origin===o)),Number(w.assumptions[other]===o),Number(m.declaredOrigin===o),
 Number(c.input.initial.some(v=>v.origin===o)),Number(m.excerpt.includes(' contradicts ')),Number(m.excerpt.includes(' may support ')),Number(id==='mem_second')];
}
function truthProbability(f,open){
 // Nonlinear response channel, chosen before fitting. Neither learner gets
 // its parameters, and no inferred likelihood changes a logical assessment.
 const [witness,shared,declared,base,opposed,modal,second]=f;
 return .55*(.12+.36*witness+.17*declared+.10*base+.10*(shared===opposed)+.08*modal+.03*second)+.35*open;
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
 const returned=Object.fromEntries(actions.map(id=>[id,draw()<truthProbability(describe(c,id,trueWorld),c.open)]));
 const data={table:t,weights,worlds,actual,target,trueWorld,returned};tables.set(c.id,data);return data;
}
const key=f=>f.join('');
function candidates(c){
 const ws=worldData(c).worlds;
 return [...new Map(actions.flatMap(id=>ws.map(w=>{const f=describe(c,id,w);return [key(f),f]}))).values()];
}
if(mode==='export'){
 const prompts=publicRows(roots).map(p=>{
  const c=roots.find(c=>c.id===p.id);
  return {...p,context:{...p.context,observations:c.packet.evidence.map(e=>({id:e.id,status:e.identityStatus,verifiedOrigin:e.verifiedOrigin})),attestations:c.input.ledger.records.map(r=>({id:r.reportId,witnessOrigins:r.witnesses.filter(w=>c.input.trustedWitnesses.includes(w.id)).map(w=>w.origin)}))},candidates:candidates(c),cue:c.cue};
 });
 const labels=train.flatMap(c=>actions.flatMap(id=>{
  const f=describe(c,id,worldData(c).trueWorld),p=truthProbability(f,c.open);
  let state=(Math.imul(Number(c.root.split('_')[1])+230043,2654435761)+(id===actions[0]?13:103))>>>0;
  return Array.from({length:4},()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return {id:c.id,f,y:Number(state/4294967296<p)};});
 }));
 assert(labels.every(r=>r.id.startsWith('train_')));
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(prompts));writeFileSync(join(dir,'train.json'),JSON.stringify(labels));writeFileSync(join(dir,'cue_train.json'),JSON.stringify(train.map(c=>({id:c.id,status:c.open}))));
 console.log(JSON.stringify({phase:'export',trainRoots:training.length,testRoots:testing.length,pairedPrompts:prompts.length,labels:labels.length}));
}else{
 const result=JSON.parse(readFileSync(join(dir,'likelihoods.json'),'utf8'));
 const scores=new Map(result.rows.map(r=>[r.id,r.values]));
 assert.equal(scores.size,test.length);
 const statusScores=new Map(result.rows.map(r=>[r.id,r.status]));
 const sizes=[4,8],kinds=['lexical','neural'];
 const arms=kinds.flatMap(kind=>[kind,kind+'_fixed',...sizes.flatMap(n=>Array.from({length:n+1},(_,k)=>kind+'_cal'+n+'_'+k))]);
 const calibration=Object.fromEntries([.55,.75,.95].map(p=>[p,Object.fromEntries(sizes.map(n=>[n,countWeights(n,p)]))]));
 const rows=[],diagnostic='status_check',availability=.95,checkCost=.01;
 for(const c of test){
  const d=worldData(c),base=mixturePrior(d.table,d.weights,.5,.75);
  const pTrue=Object.fromEntries(actions.map(id=>[id,truthProbability(describe(c,id,d.trueWorld),c.open)]));
  for(const accuracy of [.55,.75,.95])for(const arm of arms){
   const [kind,variant,count]=arm.split('_'),q=statusScores.get(c.id)[kind+'_semantic'];
   const n=variant?.startsWith('cal')?Number(variant.slice(3)):0;
   const assumed=n?(2+Number(count))/(4+n):.75;
   // The noisy diagnostic reading is a separate latent variable, not the
   // actual service state. Every reading has positive probability.
   const worlds=sharedStatusWorlds(base,q).flatMap(w=>[0,1].map(reading=>({...w,p:w.p*(reading===w.status?assumed:1-assumed),assumptions:{...w.assumptions,[diagnostic]:String(reading)}})));
   assert(Math.abs(worlds.reduce((s,w)=>s+w.p,0)-1)<1e-9);
   const l=(id,w)=>id===diagnostic?availability:scores.get(c.id)[key(describe(c,id,w))]['status'+w.status];
   for(const cost of [.15,.35]){
    let utility=0,correct=0,requests=0,checks=0,mass=0,posteriorBrier=0;
    const planCache=new Map();
    for(const first of [false,true])for(const second of [false,true])for(const verified of [false,true])for(const reading of [0,1]){
     const returned={[actions[0]]:first,[actions[1]]:second,[diagnostic]:verified};
     const weight=(first?pTrue[actions[0]]:1-pTrue[actions[0]])*(second?pTrue[actions[1]]:1-pTrue[actions[1]])*(verified?availability:1-availability)*(reading===c.open?accuracy:1-accuracy);
     let ws=worlds,menu=actions.map(id=>({id,cost})),n=0,nCheck=0,spent=0;
     if(variant)menu.push({id:diagnostic,cost:checkCost});
     let path=[];
     for(let k=0;k<2;k++){
      const cacheKey=JSON.stringify(path);
      if(!planCache.has(cacheKey))planCache.set(cacheKey,informativePlan(ws,menu,2-k,l));
      const plan=planCache.get(cacheKey);if(!plan.id)break;
      const id=plan.id,success=returned[id],outcome=success?{kind:'success',origin:id===diagnostic?String(reading):d.actual[id]}:{kind:'failure'};
      path.push([id,outcome]);
      const before=ws.length;ws=observe(ws,id,outcome,l).worlds;
      if(!success)assert.equal(ws.length,before);
      // Even a wrong reading must preserve true source identities and state.
      assert(ws.some(w=>actions.every(a=>w.assumptions[a]===d.actual[a])&&w.status===c.open));
      if(id===diagnostic){nCheck++;spent+=checkCost;}else{n++;spent+=cost;}
      menu=menu.filter(a=>a.id!==id);
     }
     assert(n+nCheck<=2);
     const possible=[...new Set(ws.map(w=>w.assessment))],assessment=possible.length===1?possible[0]:'provenance-undetermined';
     assert(assessment===d.target||assessment==='provenance-undetermined');
     const hit=Number(assessment===d.target);
     utility+=weight*(hit-spent);correct+=weight*hit;requests+=weight*n;checks+=weight*nCheck;posteriorBrier+=weight*(openProbability(ws)-c.open)**2;mass+=weight;
    }
    assert(Math.abs(mass-1)<1e-12);
    rows.push({root:c.root,episode:c.id,arm,cost,accuracy,utility,correct,requests,checks,posteriorBrier});
   }
  }
 }
 const aggregate=rs=>({trials:rs.length,expectedUtility:rs.reduce((s,r)=>s+r.utility,0),expectedCorrect:rs.reduce((s,r)=>s+r.correct,0),expectedResearch:rs.reduce((s,r)=>s+r.requests,0),expectedChecks:rs.reduce((s,r)=>s+r.checks,0),posteriorBrier:rs.reduce((s,r)=>s+r.posteriorBrier,0)/rs.length,unsupported:0});
 const report=[];
 for(const accuracy of [.55,.75,.95])for(const kind of kinds){
  const group=rows.filter(r=>r.accuracy===accuracy);
  const base=aggregate(group.filter(r=>r.arm===kind));
  const fixed=aggregate(group.filter(r=>r.arm===kind+'_fixed'));
  for(const n of sizes){
   const conditional=calibration[accuracy][n].map((prob,k)=>({k,prob,assumed:(2+k)/(4+n),...aggregate(group.filter(r=>r.arm===kind+'_cal'+n+'_'+k))}));
   const mean=key=>conditional.reduce((s,r)=>s+r.prob*r[key],0);
   const expectedUtility=mean('expectedUtility'),gainVsFixed=expectedUtility-fixed.expectedUtility;
   report.push({accuracy,kind,n,baseline:base.expectedUtility,fixed:fixed.expectedUtility,expectedUtility,gainVsFixed,expectedChecks:mean('expectedChecks'),posteriorBrier:mean('posteriorBrier'),probabilityBeatsFixed:conditional.filter(r=>r.expectedUtility>fixed.expectedUtility+1e-10).reduce((s,r)=>s+r.prob,0),breakEvenCostPerAudit:gainVsFixed/n,netAtCosts:[.01,.05,.15,.5].map(cost=>({cost,netGainVsFixed:gainVsFixed-cost*n})),conditional});
  }
 }
 const summary={protocol:'reciprocal-exact-calibration-v28',synthetic:true,testRoots:testing.length,decisionsPerCalibration:testing.length*4,budget:2,checkCost,report,caveat:'Exact binomial marginalization over all correct counts in 4 or 8 independent audited observations, Beta(2,2) predictive mean, fixed 75% comparator. Subtract sample cost once across 480 decisions; assumes stationary verifier and gold labels purchasable at stated price. Reuses V23 synthetic test roots and frozen predictors, not independent replication. No training or promotion.'};
 console.log(JSON.stringify({...summary,report:report.map(({conditional,...r})=>r)}));writeFileSync(join(dir,'exact_calibration_summary.json'),JSON.stringify(summary,null,2));
}
