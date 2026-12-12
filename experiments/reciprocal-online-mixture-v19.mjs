import {mixExperts,expertMass,fixedShare} from './reciprocal-online-mixture.mjs';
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
const train=generator(150031,192,'train'),test=generator(190037,144,'test'),roots=[...train,...test];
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
 const priors={robust:{alpha:0,novelScale:1},fitted:{alpha:1,novelScale:.5},blend:{alpha:.5,novelScale:.75}};
 const configs=Object.entries(priors).flatMap(([name,p])=>['ridge_symbolic','selected'].map(predictor=>({name:name+'_'+predictor,...p,predictor})));
 const arms=['fixed_robust','fixed_fitted','fixed_blend','fixed_mixture','adaptive_symbolic','adaptive_hybrid','adaptive_joint'];
 const blocks=['independent','witness-aligned','shared-origin','independent','witness-aligned','shared-origin'];
 const ordered=blocks.flatMap((shift,i)=>test.filter(c=>c.shift===shift).slice(i<3?0:24,i<3?24:48));
 assert.equal(new Set(ordered.map(c=>c.id)).size,144);
 const rows=[];
 for(const seed of [190081,190093,190099])for(const cost of [.15,.35])for(const arm of arms){
  const chosen=arm.startsWith('fixed_')&&arm!=='fixed_mixture'?configs.filter(c=>c.name===arm.slice(6)+'_ridge_symbolic'):arm==='adaptive_joint'?configs:configs.filter(c=>c.predictor===(arm==='adaptive_hybrid'?'selected':'ridge_symbolic'));
  assert(chosen.length);
  const equal=chosen.map(()=>1/chosen.length);let weights=equal;
  for(const [step,c] of ordered.entries()){
   const d=worldData(c),start=weights.slice();
   const l=(id,w)=>scores.get(c.id)[key(describe(c,id,w))][chosen[w.expert].predictor];
   let ws=mixExperts(chosen.map(p=>mixturePrior(d.table,d.weights,p.alpha,p.novelScale)),weights);
   let state=(Math.imul(Number(c.id.split('_')[1])+seed,2654435761))>>>0;
   const draw=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;};
   const returned=Object.fromEntries(actions.map(id=>[id,draw()<truthProbability(describe(c,id,d.trueWorld))]));
   let menu=actions.map(id=>({id,cost})),spent=0,logLoss=0,trace=[];
   for(let k=0;k<2;k++){
    const p=informativePlan(ws,menu,2-k,l);if(!p.id)break;
    const id=p.id,success=returned[id],outcome=success?{kind:'success',origin:d.actual[id]}:{kind:'failure'};
    const prev=ws.length,post=observe(ws,id,outcome,l);
    logLoss-=Math.log(post.mass);ws=post.worlds;
    if(!success)assert.equal(ws.length,prev);
    assert(ws.some(w=>actions.every(a=>w.assumptions[a]===d.actual[a])));
    menu=menu.filter(a=>a.id!==id);spent+=cost;trace.push({id,returned:success});
   }
   const posterior=expertMass(ws,chosen.length);
   // Adapt only using the acquired observations. Never use target, regime,
   // unrequested research outcomes, or evaluator correctness to learn.
   weights=arm.startsWith('adaptive_')?fixedShare(posterior,.05):equal;
   const possible=[...new Set(ws.map(w=>w.assessment))],assessment=possible.length===1?possible[0]:'provenance-undetermined';
   const correct=assessment===d.target,unsupported=!correct&&assessment!=='provenance-undetermined';assert(!unsupported);
   rows.push({episode:c.id,step,block:Math.floor(step/24),shift:c.shift,seed,cost,arm,correct,unsupported,utility:Number(correct)-spent,requests:trace.length,failed:trace.filter(x=>!x.returned).length,observedLogLoss:logLoss,trace,experts:chosen.map(x=>x.name),start,posterior,next:weights});
  }
 }
 const aggregate=rs=>({trials:rs.length,correct:rs.filter(r=>r.correct).length,unsupported:rs.filter(r=>r.unsupported).length,requests:rs.reduce((s,r)=>s+r.requests,0),failed:rs.reduce((s,r)=>s+r.failed,0),utility:rs.reduce((s,r)=>s+r.utility,0),meanUtility:rs.reduce((s,r)=>s+r.utility,0)/rs.length});
 const summary={protocol:'reciprocal-online-mixture-v19',synthetic:true,testRoots:test.length,streams:3,share:.05,overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),byBlock:blocks.map((shift,block)=>({shift,block,arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.block===block))]))})),finalWeights:rows.filter(r=>r.step===143&&r.arm.startsWith('adaptive_')).map(({seed,cost,arm,experts,next})=>({seed,cost,arm,experts,next})),caveat:'Fresh 144 synthetic roots in six successive blocks; three seeded response streams and two costs reuse the same roots. Frozen V16 likelihood predictors and V17 priors. Online expert weights learn only from each policy’s actually requested responses; no regime labels, hidden target, unrequested outcomes or correctness feedback. Fixed share 0.05 is predeclared, not optimized. Sampled trajectories, not independent replications or formal safety guarantees. Anonymous identities retain simulator slot convention.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'expected_summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'expected_rows.json'),JSON.stringify(rows,null,2));
}
