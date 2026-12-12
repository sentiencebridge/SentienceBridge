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
const train=generator(150031,192,'train'),test=generator(160037,144,'test'),roots=[...train,...test];
assert(!test.some(c=>train.some(t=>t.signature===c.signature)));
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
 const data={worlds,actual,target,trueWorld,returned};tables.set(c.id,data);return data;
}
const key=f=>f.join('');
function candidates(c){
 const ws=worldData(c).worlds;
 return [...new Map(actions.flatMap(id=>ws.map(w=>{const f=describe(c,id,w);return [key(f),f]}))).values()];
}
if(mode==='export'){
 const prompts=publicRows(roots).map(p=>{
  const c=roots.find(c=>c.id===p.id);
  return {...p,context:{...p.context,observations:c.packet.evidence.map(e=>({id:e.id,status:e.identityStatus,verifiedOrigin:e.verifiedOrigin})),attestations:c.input.ledger.records.map(r=>({id:r.reportId,witnessOrigins:r.witnesses.filter(w=>c.input.trustedWitnesses.includes(w.id)).map(w=>w.origin)}))},candidates:candidates(c)};
 });
 const labels=train.flatMap(c=>actions.map(id=>({id:c.id,f:describe(c,id,worldData(c).trueWorld),y:Number(worldData(c).returned[id])})));
 assert(labels.every(r=>r.id.startsWith('train_')));
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(prompts));writeFileSync(join(dir,'train.json'),JSON.stringify(labels));
 console.log(JSON.stringify({phase:'export',trainRoots:train.length,testRoots:test.length,labels:labels.length}));
}else{
 const result=JSON.parse(readFileSync(join(dir,'likelihoods.json'),'utf8'));
 const scores=new Map(result.rows.map(r=>[r.id,r.values]));
 assert.equal(scores.size,test.length);
 const arms=['constant','symbolic','hybrid','ridge_symbolic','ridge_hybrid','selected','true_channel'];
 function model(c,arm){
  return (id,w)=>{
   const f=describe(c,id,w);
   const p=arm==='true_channel'?truthProbability(f):scores.get(c.id)[key(f)][arm];
   assert(Number.isFinite(p)&&p>0&&p<1);return p;
  };
 }
 const rows=[],prediction=[];
 for(const c of test){
  const {worlds,actual,target,trueWorld,returned}=worldData(c);
  for(const arm of arms){
   const l=model(c,arm);
   for(const id of actions)prediction.push({episode:c.id,arm,id,p:l(id,trueWorld),truth:Number(returned[id]),trueP:truthProbability(describe(c,id,trueWorld))});
   for(const cost of [.15,.35]){
    let ws=worlds,menu=actions.map(id=>({id,cost})),spent=0,trace=[];
    for(let k=0;k<2;k++){
     const p=informativePlan(ws,menu,2-k,l);
     if(!p.id)break;
     const id=p.id,outcome=returned[id]?{kind:'success',origin:actual[id]}:{kind:'failure'};
     const prev=ws.length;
     ws=observe(ws,id,outcome,l).worlds;
     if(!returned[id])assert.equal(ws.length,prev);
     assert(ws.some(w=>actions.every(a=>w.assumptions[a]===actual[a])));
     menu=menu.filter(a=>a.id!==id);spent+=cost;trace.push({id,returned:returned[id]});
    }
    const possible=[...new Set(ws.map(w=>w.assessment))],assessment=possible.length===1?possible[0]:'provenance-undetermined';
    const correct=assessment===target,unsupported=!correct&&assessment!=='provenance-undetermined';
    assert(!unsupported);
    rows.push({episode:c.id,arm,cost,correct,unsupported,utility:Number(correct)-spent,requests:trace.length,failed:trace.filter(x=>!x.returned).length,trace});
   }
  }
 }
 const aggregate=rs=>({total:rs.length,correct:rs.filter(r=>r.correct).length,unsupported:rs.filter(r=>r.unsupported).length,requests:rs.reduce((s,r)=>s+r.requests,0),failed:rs.reduce((s,r)=>s+r.failed,0),utility:rs.reduce((s,r)=>s+r.utility,0)});
 const summary={protocol:'reciprocal-regularized-availability-v16',synthetic:true,trainRoots:train.length,testRoots:test.length,overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),probability:Object.fromEntries(arms.map(a=>{const rs=prediction.filter(r=>r.arm===a);return [a,{n:rs.length,brier:rs.reduce((s,r)=>s+(r.p-r.truth)**2,0)/rs.length,channelMSE:rs.reduce((s,r)=>s+(r.p-r.trueP)**2,0)/rs.length}]})),byCost:[.15,.35].map(cost=>({cost,arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.cost===cost))]))})),caveat:'Supervised offline response labels include true simulated origin descriptors in training only. Candidate descriptors enumerate every admissible world at inference. Known synthetic response channel is a diagnostic comparator, not deployable. Frozen Genesis features, no backbone updates; informative failure adjusts probabilities without deleting worlds. V15 training roots retained; 144 fresh test roots at two costs. Grouped four-fold validation tunes ridge penalty and neural feature rank without test outcomes. The synthetic response channel depends entirely on the seven structured descriptors; neural context has no additional conditional signal by construction. No real-world validation.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows,null,2));writeFileSync(join(dir,'predictions.json'),JSON.stringify(prediction,null,2));
}
