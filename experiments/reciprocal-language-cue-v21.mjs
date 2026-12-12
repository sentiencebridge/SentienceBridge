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
const training=generator(210031,192,'train'),testing=generator(210037,96,'test');
assert(!testing.some(c=>training.some(t=>t.signature===c.signature)));
const templates={
 train:[
  ['The registry is open and the archive is closed.','The registry is closed and the archive is open.'],
  ['The registry is available but the archive is unavailable.','The registry is unavailable but the archive is available.'],
  ['The archive cannot respond; the registry can respond.','The archive can respond; the registry cannot respond.'],
  ['The archive is offline while the registry is online.','The archive is online while the registry is offline.']],
 test:[
  ['Although the archive is open, the registry is closed.','Although the archive is closed, the registry is open.'],
  ['The archive accepts inquiries; the registry does not.','The registry accepts inquiries; the archive does not.'],
  ['The archive is operating, but not the registry.','The registry is operating, but not the archive.'],
  ['Requests to the archive work. Requests to the registry fail.','Requests to the archive fail. Requests to the registry work.']]
};
// All arrays ordered [available, unavailable] below; swap first test group
// and remaining test rows whose first wording indicates nonavailability.
templates.test=templates.test.map(([a,b])=>[b,a]);
function pair(cs,split){
 return cs.flatMap((c,i)=>[0,1].map(open=>({...c,id:c.id+'_'+open,cue:templates[split][i%4][open?0:1],open,template:i%4,root:c.id})));
}
const train=pair(training,'train'),test=pair(testing,'test'),roots=[...train,...test];
assert(templates.train.flat().every(t=>!templates.test.flat().includes(t)));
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
  let state=(Math.imul(Number(c.root.split('_')[1])+210043,2654435761)+(id===actions[0]?13:103))>>>0;
  return Array.from({length:4},()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return {id:c.id,f,y:Number(state/4294967296<p)};});
 }));
 assert(labels.every(r=>r.id.startsWith('train_')));
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(prompts));writeFileSync(join(dir,'train.json'),JSON.stringify(labels));
 console.log(JSON.stringify({phase:'export',trainRoots:training.length,testRoots:testing.length,pairedPrompts:prompts.length,labels:labels.length}));
}else{
 const result=JSON.parse(readFileSync(join(dir,'likelihoods.json'),'utf8'));
 const scores=new Map(result.rows.map(r=>[r.id,r.values]));
 assert.equal(scores.size,test.length);
 const arms=['structured','lexical','neural','lexical_neural','oracle_channel'];
 const rows=[],prediction=[];
 for(const c of test){
  const d=worldData(c),worlds=mixturePrior(d.table,d.weights,.5,.75);
  const pTrue=Object.fromEntries(actions.map(id=>[id,truthProbability(describe(c,id,d.trueWorld),c.open)]));
  for(const arm of arms){
   const l=(id,w)=>{
    const f=describe(c,id,w),p=arm==='oracle_channel'?truthProbability(f,c.open):scores.get(c.id)[key(f)][arm];
    assert(p>0&&p<1&&Number.isFinite(p));return p;
   };
   for(const id of actions){
    const p=worlds.reduce((v,w)=>v+w.p*l(id,w),0),t=pTrue[id];
    prediction.push({root:c.root,episode:c.id,template:c.template,open:c.open,arm,id,p,trueP:t,conditional:l(id,d.trueWorld),brier:t*(1-p)**2+(1-t)*p**2});
   }
   for(const cost of [.15,.35]){
    let utility=0,correct=0,requests=0,mass=0;
    for(const first of [false,true])for(const second of [false,true]){
     const returned={[actions[0]]:first,[actions[1]]:second},weight=(first?pTrue[actions[0]]:1-pTrue[actions[0]])*(second?pTrue[actions[1]]:1-pTrue[actions[1]]);
     let ws=worlds,menu=actions.map(id=>({id,cost})),n=0;
     for(let k=0;k<2;k++){
      const plan=informativePlan(ws,menu,2-k,l);if(!plan.id)break;
      const id=plan.id,success=returned[id],outcome=success?{kind:'success',origin:d.actual[id]}:{kind:'failure'};
      const before=ws.length;ws=observe(ws,id,outcome,l).worlds;
      if(!success)assert.equal(ws.length,before);
      assert(ws.some(w=>actions.every(a=>w.assumptions[a]===d.actual[a])));
      menu=menu.filter(a=>a.id!==id);n++;
     }
     const possible=[...new Set(ws.map(w=>w.assessment))],assessment=possible.length===1?possible[0]:'provenance-undetermined';
     assert(assessment===d.target||assessment==='provenance-undetermined');
     const hit=Number(assessment===d.target);utility+=weight*(hit-cost*n);correct+=weight*hit;requests+=weight*n;mass+=weight;
    }
    assert(Math.abs(mass-1)<1e-12);rows.push({root:c.root,episode:c.id,template:c.template,open:c.open,arm,cost,utility,correct,requests});
   }
  }
 }
 const aggregate=rs=>({trials:rs.length,expectedUtility:rs.reduce((s,r)=>s+r.utility,0),expectedCorrect:rs.reduce((s,r)=>s+r.correct,0),expectedRequests:rs.reduce((s,r)=>s+r.requests,0),unsupported:0});
 function predictStats(arm){
  const rs=prediction.filter(r=>r.arm===arm),pairs=rs.filter(r=>r.open===1).map(r=>{
   const b=rs.find(v=>v.root===r.root&&v.id===r.id&&v.open===0);assert(b);return r.p-b.p;
  });
  return {n:rs.length,marginalExpectedBrier:rs.reduce((s,r)=>s+r.brier,0)/rs.length,channelMSE:rs.reduce((s,r)=>s+(r.conditional-r.trueP)**2,0)/rs.length,pairedDirection:pairs.filter(v=>v>1e-6).length,pairs:pairs.length,meanCueEffect:pairs.reduce((a,b)=>a+b,0)/pairs.length};
 }
 const summary={protocol:'reciprocal-language-cue-v21',synthetic:true,trainRoots:training.length,testRoots:testing.length,overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),prediction:Object.fromEntries(arms.map(a=>[a,predictStats(a)])),byTemplate:[0,1,2,3].map(template=>({template,arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.template===template))]))})),caveat:'Paired public status cues are the only new signal; synthetic wording and response channel are constructed. Four sampled outcomes per training action; held-out wording families and roots, exact response expectation at evaluation. Frozen V3 Genesis; simple lexical baseline with unigram/bigram features, no cue bit provided to fitted predictors. Oracle channel uses hidden simulated availability state and is diagnostic only. Fixed blended prior, no deployment.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'expected_summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'expected_rows.json'),JSON.stringify(rows,null,2));writeFileSync(join(dir,'marginal_predictions.json'),JSON.stringify(prediction,null,2));
}
