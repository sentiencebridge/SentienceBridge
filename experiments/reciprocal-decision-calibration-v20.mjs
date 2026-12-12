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
const train=generator(150031,192,'train'),test=generator(200037,216,'test'),roots=[...train,...test];
assert(!test.some(c=>train.some(t=>t.signature===c.signature)));
// Predeclared shift: modify latent origin generation, never public inputs.
// Each of the three groups contains 72 fresh roots; first 24 per group calibrate, remaining 48 evaluate.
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
 const calibration=test.slice(0,72),heldout=test.slice(72);
 assert.equal(heldout.length,144);
 assert(!heldout.some(c=>calibration.some(v=>v.signature===c.signature)));
 const priors={robust:{alpha:0,novelScale:1},fitted:{alpha:1,novelScale:.5},blend:{alpha:.5,novelScale:.75}};
 const costs=[.15,.35],scales=[.5,.75,1,1.25,1.5];
 const configs=Object.entries(priors).flatMap(([name,p])=>['ridge_symbolic','selected'].flatMap(predictor=>scales.map(scale=>({prior:name,predictor,scale,...p}))));
 function run(c,cost,config){
  const d=worldData(c),worlds=mixturePrior(d.table,d.weights,config.alpha,config.novelScale);
  const l=(id,w)=>scores.get(c.id)[key(describe(c,id,w))][config.predictor];
  const pTrue=Object.fromEntries(actions.map(id=>[id,truthProbability(describe(c,id,d.trueWorld))]));
  let utility=0,correct=0,requests=0,failed=0,mass=0;
  for(const first of [false,true])for(const second of [false,true]){
   const returned={[actions[0]]:first,[actions[1]]:second};
   const weight=(first?pTrue[actions[0]]:1-pTrue[actions[0]])*(second?pTrue[actions[1]]:1-pTrue[actions[1]]);
   let ws=worlds,menu=actions.map(id=>({id,cost:cost*config.scale})),n=0,f=0;
   for(let k=0;k<2;k++){
    const p=informativePlan(ws,menu,2-k,l);if(!p.id)break;
    const id=p.id,success=returned[id],outcome=success?{kind:'success',origin:d.actual[id]}:{kind:'failure'};
    const prev=ws.length;ws=observe(ws,id,outcome,l).worlds;
    if(!success){assert.equal(ws.length,prev);f++;}
    assert(ws.some(w=>actions.every(a=>w.assumptions[a]===d.actual[a])));
    menu=menu.filter(a=>a.id!==id);n++;
   }
   const possible=[...new Set(ws.map(w=>w.assessment))],assessment=possible.length===1?possible[0]:'provenance-undetermined';
   assert(assessment===d.target||assessment==='provenance-undetermined');
   const hit=Number(assessment===d.target);
   // Cost multiplier changes planning only. The real scoring cost is fixed.
   utility+=weight*(hit-n*cost);correct+=weight*hit;requests+=weight*n;failed+=weight*f;mass+=weight;
  }
  assert(Math.abs(mass-1)<1e-12);
  return {utility,correct,requests,failed};
 }
 function tune(candidates){
  return candidates.map(config=>({config,utility:calibration.reduce((s,c)=>s+costs.reduce((n,cost)=>n+run(c,cost,config).utility,0),0)})).sort((a,b)=>b.utility-a.utility||Math.abs(a.config.scale-1)-Math.abs(b.config.scale-1)||a.config.prior.localeCompare(b.config.prior)||a.config.predictor.localeCompare(b.config.predictor));
 }
 const grid=tune(configs);
 const policies={
  robust:configs.find(c=>c.prior==='robust'&&c.predictor==='ridge_symbolic'&&c.scale===1),
  blend:configs.find(c=>c.prior==='blend'&&c.predictor==='ridge_symbolic'&&c.scale===1),
  tuned_symbolic:grid.find(r=>r.config.predictor==='ridge_symbolic').config,
  tuned_hybrid:grid.find(r=>r.config.predictor==='selected').config,
  selected:grid[0].config
 };
 const rows=[];
 for(const c of heldout)for(const cost of costs)for(const [arm,config] of Object.entries(policies)){
  rows.push({episode:c.id,shift:c.shift,cost,arm,...run(c,cost,config)});
 }
 const aggregate=rs=>({trials:rs.length,expectedCorrect:rs.reduce((s,r)=>s+r.correct,0),expectedRequests:rs.reduce((s,r)=>s+r.requests,0),expectedFailed:rs.reduce((s,r)=>s+r.failed,0),expectedUtility:rs.reduce((s,r)=>s+r.utility,0),unsupported:0});
 const arms=Object.keys(policies);
 const summary={protocol:'reciprocal-decision-calibration-v20',synthetic:true,calibrationRoots:calibration.length,testRoots:heldout.length,grid,policies,overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),byShift:Object.fromEntries(['independent','witness-aligned','shared-origin'].map(shift=>[shift,Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.shift===shift))]))])),caveat:'Decision-focused grid calibration on 72 synthetic roots, evaluated on 144 separate roots; frozen V16 neural and structured likelihood predictors; actual costs unchanged across policies. Exact expectation over response outcomes conditional on true simulated identities, used only by evaluator. Not an online learner or real-world validation.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'expected_summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'expected_rows.json'),JSON.stringify(rows,null,2));
}
