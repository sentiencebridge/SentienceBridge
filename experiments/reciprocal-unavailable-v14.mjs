// Enumerate every reachable state in a bounded two-query simulator.
// Policies see only observed public packets; evaluator retains hidden truth.
import {solveFinite} from './reciprocal-finite-lookahead.mjs';
import {cases,publicRows,trial} from './reciprocal-proposals.mjs';
import {makeLearningPacket} from './cognitive-language-interface.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {chooseRobust,robustWeights} from './cognitive-assumption-robust.mjs';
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
const gateRoots=generator(140031,72,'calibration'),testRoots=generator(140037,144,'test');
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
 const raw=JSON.parse(readFileSync(join(dir,'scores.json'),'utf8')),scores=new Map(raw.map(r=>[r.id,r]));
 assert.equal(scores.size,evaluation.length);assert(evaluation.every(c=>scores.has(c.id)));
 const gate=roots.filter(c=>c.split==='calibration'),test=roots.filter(c=>c.split==='test');
 const regimes=[{name:'reliable',availability:[.95,.95]},{name:'asymmetric',availability:[.35,.90]},{name:'unreliable',availability:[.40,.40]}];
 function menuFor(root,cost,regime){
  const reverse=Number(root.id.split('_')[1])/4%2;
  return actions.slice(1).map((id,i)=>({id,cost,availability:regime.availability[reverse?1-i:i]}));
 }
 function samples(root,menu){
  // Stable shared random numbers across arms and cost variants.
  let seed=(Math.imul(Number(root.id.split('_')[1])+140039,2654435761)+(root.split==='test'?17:97))>>>0;
  const draw=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
  return Object.fromEntries(menu.map(a=>[a.id,draw()<a.availability]));
 }
 function plan(c,remaining,left,aware){
  const t=buildEnvironments(c.input);assert(t.complete);
  const weights=Object.fromEntries(t.ids.map(id=>[id,robustWeights(c.input,t,id,models,'robust')]));
  const worlds=t.worlds.map(w=>({...w,p:t.ids.reduce((v,id)=>v*weights[id][w.assumptions[id]],1)}));
  assert(worlds.every(w=>w.p>0&&Number.isFinite(w.p)));
  assert(Math.abs(worlds.reduce((a,w)=>a+w.p,0)-1)<1e-8);
  return solveFinite(worlds,remaining.map(a=>({...a,availability:aware?a.availability:1})),left);
 }
 function choose(c,remaining,cost,key){
  const q=scores.get(c.id)[key][costs.indexOf(cost)];assert(q.length===3&&q.every(Number.isFinite));
  return [null,...remaining.map(a=>a.id)].sort((a,b)=>q[actions.indexOf(b)]-q[actions.indexOf(a)]||actions.indexOf(a)-actions.indexOf(b))[0];
 }
 function rollout(root,cost,regime,arm,threshold=null){
  let c=root,remaining=menuFor(root,cost,regime),spent=0,trace=[];
  const returned=samples(root,remaining);
  for(let k=0;k<2;k++){
   const p=plan(c,remaining,2-k,arm!=='optimistic');
   let id=p.id;
   if(k===0&&['hybrid','symbolic_residual'].includes(arm))id=choose(c,remaining,cost,arm);
   if(k===0&&arm==='gated'&&threshold!==null){
    const n=choose(c,remaining,cost,'hybrid'),q=scores.get(c.id).hybrid[costs.indexOf(cost)];
    if(q[actions.indexOf(n)]-q[actions.indexOf(id)]>threshold)id=n;
   }
   if(!id)break;
   const a=remaining.find(a=>a.id===id);assert(a);
   trace.push({id,returned:returned[id]});spent+=a.cost;
   remaining=remaining.filter(a=>a.id!==id);
   if(returned[id])c=nodes.get(c.children[id]);
   // Failure reveals nothing about the identity; it only consumes the query.
   assert(c&&remaining.every(a=>c.packet.unresolvedIds.includes(a.id)));
  }
  assert(new Set(trace.map(t=>t.id)).size===trace.length);
  const r=trial(c,null,0);
  return {correct:r.correct,unsupported:r.unsupported,requests:trace.length,failures:trace.filter(t=>!t.returned).length,utility:Number(r.correct)-spent,trace};
 }
 function oracle(c,remaining,returned){
  let best=Number(trial(c,null,0).correct);
  for(const a of remaining){
   const next=returned[a.id]?nodes.get(c.children[a.id]):c;
   best=Math.max(best,oracle(next,remaining.filter(b=>b.id!==a.id),returned)-a.cost);
  }
  return best;
 }
 const thresholds=[null,0,.05,.15,.30],calibration=[];
 for(const regime of regimes)for(const cost of costs){
  const options=thresholds.map(threshold=>({threshold,gain:gate.reduce((s,c)=>s+rollout(c,cost,regime,'gated',threshold).utility-rollout(c,cost,regime,'aware').utility,0)})).sort((a,b)=>b.gain-a.gain||(b.threshold??Infinity)-(a.threshold??Infinity));
  calibration.push({regime:regime.name,cost,threshold:options[0].threshold,options});
 }
 const arms=['optimistic','aware','symbolic_residual','hybrid','gated'],rows=[];
 for(const c of test)for(const regime of regimes)for(const cost of costs){
  const menu=menuFor(c,cost,regime),upper=oracle(c,menu,samples(c,menu));
  const threshold=calibration.find(x=>x.regime===regime.name&&x.cost===cost).threshold;
  for(const arm of arms){
   const r=rollout(c,cost,regime,arm,threshold);assert(r.utility<=upper+1e-9);
   if(arm==='gated'&&threshold===null)assert.deepEqual(r,rollout(c,cost,regime,'aware'));
   rows.push({episode:c.id,regime:regime.name,cost,arm,...r,regret:upper-r.utility});
  }
 }
 const aggregate=rs=>({total:rs.length,correct:rs.filter(r=>r.correct).length,unsupported:rs.filter(r=>r.unsupported).length,requests:rs.reduce((s,r)=>s+r.requests,0),failed:rs.reduce((s,r)=>s+r.failures,0),utility:rs.reduce((s,r)=>s+r.utility,0),regret:rs.reduce((s,r)=>s+r.regret,0)});
 const summary={protocol:'reciprocal-unavailable-v14',synthetic:true,testEpisodes:test.length,gateEpisodes:gate.length,calibration,overall:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a))])),byRegime:regimes.map(regime=>({regime:regime.name,arms:Object.fromEntries(arms.map(a=>[a,aggregate(rows.filter(r=>r.arm===a&&r.regime===regime.name))]))})),caveat:'Paired synthetic availability failures independent of hidden identity, fixed V9 perfect-response heads, aware symbolic planner replans with observed identities and remaining menu. Calibration selects neural first-action override relative to stronger aware planner. No new neural fitting; no deployment claim.'};
 console.log(JSON.stringify(summary));writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows,null,2));
}
