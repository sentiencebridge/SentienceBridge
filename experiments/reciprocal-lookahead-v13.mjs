// Enumerate every reachable state in a bounded two-query simulator.
// Policies see only observed public packets; evaluator retains hidden truth.
import {lookahead} from './reciprocal-finite-lookahead.mjs';
import {cases,publicRows,trial} from './reciprocal-proposals.mjs';
import {makeLearningPacket} from './cognitive-language-interface.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {chooseRobust} from './cognitive-assumption-robust.mjs';
import {buildEnvironments} from './cognitive-assumption-environments.mjs';
import {resolvedInput} from './cognitive-assumption-environments.mjs';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
const [mode,dir]=process.argv.slice(2);assert(['export','evaluate'].includes(mode)&&dir);
mkdirSync(dir,{recursive:true});
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
const models=trainRobust(),nodes=new Map(),actions=[null,'mem_first','mem_second'];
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
const gateRoots=generator(130031,72,'calibration'),testRoots=generator(130037,144,'test');
assert(!testRoots.some(c=>gateRoots.some(g=>g.signature===c.signature)));
const roots=[...gateRoots,...testRoots];
function expand(c,depth=0){
 assert(depth<=2&&!nodes.has(c.id));nodes.set(c.id,c);
 c.children={};
 for(const id of c.packet.unresolvedIds){
  assert(actions.includes(id)&&depth<2);
  const input=resolvedInput(c.input,{[id]:c.truthOrigins[id]});
  const packet=makeLearningPacket(input,models);
  assert(!packet.unresolvedIds.includes(id)&&packet.unresolvedIds.length===c.packet.unresolvedIds.length-1);
  const child={...c,id:c.id+'_'+id.slice(4),input,packet,stage:depth+1};
  c.children[id]=child.id;expand(child,depth+1);
 }
}
for(const c of roots)expand(c);
const train=c=>false;
const all=[...nodes.values()],training=all.filter(train),evaluation=all.filter(c=>!train(c));
const legal=c=>actions.map(id=>id===null||Object.hasOwn(c.children,id));
const costs=[.15,.35];
function symbolicReturn(c,cost){
 const id=c.packet.nextResearch?.reportId;
 if(!id)return Number(trial(c,null,0).correct);
 assert(Object.hasOwn(c.children,id));
 return symbolicReturn(nodes.get(c.children[id]),cost)-cost;
}
function returns(c,cost){
 return actions.map((id,i)=>!legal(c)[i]?null:i===0?Number(trial(c,null,0).correct):symbolicReturn(nodes.get(c.children[id]),cost)-cost);
}
assert(training.every(c=>c.split==='calibration'));

function features(c){
 const t=buildEnvironments(c.input);assert(t.complete);
 const p=chooseRobust(c.input,t,models,'robust-cost');
 const base=actions.indexOf(c.packet.nextResearch?.reportId??null);
 const fs=[Number(base===0),Number(base===1),Number(base===2),c.packet.unresolvedIds.length,c.packet.possibleAssessments.length];
 for(const id of actions.slice(1)){
  const f=p.features.find(x=>x.id===id);
  fs.push(Number(c.packet.unresolvedIds.includes(id)),f?.before??0,f?.informationGain??0,f?.invariantFraction??0,f?.expectedSuccess??0);
 }
 assert(fs.every(Number.isFinite));return fs;
}
if(mode==='export'){
 const prompts=publicRows(all).map(p=>{const c=nodes.get(p.id);return {...p,symbolic:features(c),baseline:actions.indexOf(c.packet.nextResearch?.reportId??null),context:{...p.context,
 observations:c.packet.evidence.map(e=>({id:e.id,status:e.identityStatus,verifiedOrigin:e.verifiedOrigin})),
 attestations:c.input.ledger.records.map(r=>({id:r.reportId,witnessOrigins:r.witnesses.filter(w=>c.input.trustedWitnesses.includes(w.id)).map(w=>w.origin)}))}};});
 const labels=training.map(c=>({id:c.id,returns:costs.map(cost=>returns(c,cost)),legal:legal(c)}));
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(prompts));writeFileSync(join(dir,'train.json'),JSON.stringify(labels));
 console.log(JSON.stringify({phase:'export',roots:roots.length,states:all.length,training:training.length,evaluation:evaluation.length}));
}else{
 const raw=JSON.parse(readFileSync(join(dir,'scores.json'),'utf8'));const scores=new Map(raw.map(r=>[r.id,r]));
 assert.equal(scores.size,evaluation.length);assert(evaluation.every(c=>scores.has(c.id)));
 const gate=roots.filter(c=>c.split==='calibration'&&!train(c)),test=roots.filter(c=>c.split==='test');
 const budget=2;
 function neural(c,cost,key){
  const p=scores.get(c.id)[key];assert(p.length===3&&p.every(x=>Number.isFinite(x)&&x>=0&&x<=1));
  return [0,1,2].filter(i=>legal(c)[i]).sort((a,b)=>(p[b]-(b?cost:0))-(p[a]-(a?cost:0))||a-b)[0];
 }
 function values(c,cost,key='hybrid'){
  const q=scores.get(c.id)[key][costs.indexOf(cost)];assert(q.length===3&&q.every(Number.isFinite));return q;
 }
 function chooseQ(c,cost,key='hybrid'){
  const q=values(c,cost,key);return [0,1,2].filter(i=>legal(c)[i]).sort((a,b)=>q[b]-q[a]||a-b)[0];
 }
 function rollout(root,cost,arm,threshold=null){
  let c=root,queries=0,trace=[];
  for(let k=0;k<budget;k++){
   const base=actions.indexOf(c.packet.nextResearch?.reportId??null);assert(legal(c)[base]);
   let a=base;
   if(arm==='prior'||arm==='expanded')a=neural(c,cost,arm==='prior'?'prior':'probabilities');
   if(['symbolic_residual','hybrid','neural_residual','gated','global_gate','confirmed_gate'].includes(arm)&&k===0)a=chooseQ(c,cost,['gated','global_gate','confirmed_gate'].includes(arm)?'symbolic_residual':arm);
   if(['gated','global_gate','confirmed_gate'].includes(arm)&&threshold!==null&&k===0){
    const n=chooseQ(c,cost),q=values(c,cost);
    if(q[n]-q[a]>threshold)a=n;
   }
   if(['lookahead','hybrid_lookahead','residual_lookahead'].includes(arm)){
    const plan=lookahead(c.input,buildEnvironments(c.input),models,cost,budget-k);
    a=actions.indexOf(plan.id);assert(legal(c)[a]);
    if(k===0&&arm!=='lookahead')a=chooseQ(c,cost,arm==='hybrid_lookahead'?'hybrid':'symbolic_residual');
   }
   if(arm==='stop')a=0;
   if(!a)break;
   assert(legal(c)[a]);trace.push({state:c.id,action:actions[a]});c=nodes.get(c.children[actions[a]]);queries++;
  }
  const r=trial(c,null,0);return {correct:r.correct,unsupported:r.unsupported,queries,utility:Number(r.correct)-queries*cost,trace,final:c.id};
 }
 function oracle(c,cost,left){
  let best=Number(trial(c,null,0).correct);
  if(left)for(const child of Object.values(c.children))best=Math.max(best,oracle(nodes.get(child),cost,left-1)-cost);
  return best;
 }
 // Select a threshold per announced cost using calibration roots only.
 // Independently report a conservative simultaneous Hoeffding screen.
 // This screen assumes independent bounded calibration episodes; it is not
 // a deployment guarantee or a claim about real-world distributions.
 const thresholds=[null,0,.1,.25,.5],alpha=.05;
 function stats(cost,threshold){
  const ds=gate.map(c=>rollout(c,cost,'gated',threshold).utility-rollout(c,cost,'symbolic_residual').utility);
  const mean=ds.reduce((a,b)=>a+b,0)/ds.length;
  const bound=1+2*cost;
  assert(ds.every(x=>Math.abs(x)<=bound+1e-9));
  return {threshold,mean,gain:mean*ds.length,lower:threshold===null?0:mean-2*bound*Math.sqrt(Math.log((costs.length*(thresholds.length-1))/alpha)/(2*ds.length))};
 }
 const calibration=costs.map(cost=>{
  const options=thresholds.map(t=>stats(cost,t)).sort((a,b)=>b.gain-a.gain||(b.threshold??Infinity)-(a.threshold??Infinity));
  const chosen=options[0].threshold;
  const confirmed=options.filter(x=>x.lower>0).sort((a,b)=>b.lower-a.lower)[0]?.threshold??null;
  return {cost,chosen,confirmed,options};
 });
 const rows=[],arms=['symbolic','expanded','symbolic_residual','neural_residual','hybrid','global_gate','gated','confirmed_gate','lookahead','hybrid_lookahead','residual_lookahead','stop'];
 for(const c of test)for(const cost of costs){
  const upper=oracle(c,cost,budget),policy=calibration.find(x=>x.cost===cost);
  for(const arm of arms){
   const threshold=arm==='global_gate'?0:arm==='confirmed_gate'?policy.confirmed:policy.chosen;
   const r=rollout(c,cost,arm,threshold);assert(r.utility<=upper+1e-9);
   if(['gated','confirmed_gate'].includes(arm)&&threshold===null)assert.deepEqual(r,rollout(c,cost,'symbolic_residual'));
   rows.push({episode:c.id,regime:c.regime,cost,arm,...r,regret:upper-r.utility});
  }
 }
 // Paired episode bootstrap, holding cost variants within a root together.
 function paired(arm){
  const ds=test.map(c=>costs.reduce((sum,cost)=>sum+rows.find(r=>r.episode===c.id&&r.cost===cost&&r.arm===arm).utility-rows.find(r=>r.episode===c.id&&r.cost===cost&&r.arm==='symbolic_residual').utility,0)/costs.length);
  let state=120043;const reps=[];
  for(let j=0;j<2000;j++){
   let total=0;for(let k=0;k<ds.length;k++){state=(Math.imul(state,1664525)+1013904223)>>>0;total+=ds[Math.floor(state/4294967296*ds.length)];}
   reps.push(total/ds.length);
  }
  reps.sort((a,b)=>a-b);return {n:ds.length,mean:ds.reduce((a,b)=>a+b,0)/ds.length,descriptive95:[reps[50],reps[1950]],positive:ds.filter(x=>x>1e-9).length,negative:ds.filter(x=>x< -1e-9).length};
 }
 const aggregate=rs=>({total:rs.length,correct:rs.filter(r=>r.correct).length,unsupported:rs.filter(r=>r.unsupported).length,requests:rs.reduce((s,r)=>s+r.queries,0),utility:rs.reduce((s,r)=>s+r.utility,0),regret:rs.reduce((s,r)=>s+r.regret,0)});
 const summary={protocol:'reciprocal-lookahead-v13',synthetic:true,trainStates:training.length,testEpisodes:test.length,gateEpisodes:gate.length,calibration,paired:Object.fromEntries(['global_gate','gated','confirmed_gate'].map(a=>[a,paired(a)])),
 overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),
 byRegime:['one-base','two-base'].map(regime=>({regime,arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.regime===regime))]))})),
 byCost:costs.map(cost=>({cost,arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.cost===cost))]))})),
 caveat:'Frozen V9 heads, fresh seeded synthetic configurations. Finite two-query lookahead assumes independent origin probabilities and perfect returns, replans after each reveal (does not preserve initial posterior for novel identities). Hybrid and symbolic residual first choice followed by actual-cost lookahead. Compare to full lookahead; no deployment guarantee.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows,null,2));
}
