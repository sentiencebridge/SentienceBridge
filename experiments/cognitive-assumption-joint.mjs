// Probability-aware planning on canonical identity patterns. Assumes
// independent per-report probabilities and exchangeable anonymous slots.
// Multiplicity restores the mass of every represented concrete assignment.
// No probability removes a possible world or changes an evidence assessment.
import {robustWeights} from './cognitive-assumption-robust.mjs';
export function weightedCanonical(input,table,models){
 if(!table.complete)throw Error('Incomplete canonical table');
 const weights=Object.fromEntries(table.ids.map(id=>[id,robustWeights(input,table,id,models,'robust')]));
 for(const id of table.ids){
  const w=weights[id],p=w[table.slots[0]];
  if(table.slots.some(o=>Math.abs(w[o]-p)>1e-12))throw Error('Nonexchangeable anonymous weights');
 }
 const worlds=table.worlds.map(w=>{
  const k=new Set(Object.values(w.assumptions).filter(o=>table.slots.includes(o))).size;
  let multiplicity=1;
  for(let j=0;j<k;j++)multiplicity*=table.slots.length-j;
  const p=multiplicity*table.ids.reduce((v,id)=>v*weights[id][w.assumptions[id]],1);
  return {...w,p,multiplicity};
 });
 if(Math.abs(worlds.reduce((s,w)=>s+w.p,0)-1)>1e-9||worlds.reduce((s,w)=>s+w.multiplicity,0)!==table.cartesianCount)throw Error('Mass mismatch');
 return worlds;
}
export function planJoint(input,table,models,menu,{budget=2,mode='lookahead',joint=null}={}){
 if(!['lookahead','myopic'].includes(mode)||!Number.isInteger(budget)||budget<0||budget>3)throw Error('Invalid settings');
 if(!table.complete)return {id:null,value:0,reason:table.reason,actions:[]};
 if(new Set(menu.map(a=>a.id)).size!==menu.length||menu.some(a=>!table.ids.includes(a.id)||!Number.isFinite(a.cost)||a.cost<0||!Number.isFinite(a.availability)||a.availability<0||a.availability>1))throw Error('Invalid menu');
 const worlds=joint?jointWorlds(input,table,models,joint):weightedCanonical(input,table,models);
 // Observation branches preserve identities of previously revealed sources,
 // not arbitrary canonical names from the fixed enumeration order.
 function outcome(w,id,observed){
  const origin=w.assumptions[id];
  if(table.named.includes(origin))return origin;
  const match=observed.find(x=>w.assumptions[x]===origin);
  return match?'shared:'+match:'anonymous:new';
 }
 function solve(ws,actions,left,observed){
  const invariant=new Set(ws.map(w=>w.assessment)).size===1;
  if(invariant||!left||!actions.length)return {id:null,value:Number(invariant),actions:[],reason:invariant?'invariant':'budget-or-menu'};
  const total=ws.reduce((s,w)=>s+w.p,0);
  const ranked=actions.map(a=>{
   const rest=actions.filter(b=>b.id!==a.id),groups=new Map();
   for(const w of ws){const o=outcome(w,a.id,observed);if(!groups.has(o))groups.set(o,[]);groups.get(o).push(w);}
   const next=mode==='myopic'?0:left-1;
   const branches=[...groups].map(([origin,g])=>({origin,probability:g.reduce((s,w)=>s+w.p,0)/total,plan:solve(g,rest,next,[...observed,a.id])}));
   const unavailable=solve(ws,rest,next,observed);
   return {id:a.id,expected:a.availability*branches.reduce((s,b)=>s+b.probability*b.plan.value,0)+(1-a.availability)*unavailable.value-a.cost,branches,unavailable};
  }).sort((a,b)=>b.expected-a.expected||a.id.localeCompare(b.id));
  const best=ranked[0];
  return best.expected>1e-12?{id:best.id,value:best.expected,reason:mode,actions:ranked}:{id:null,value:0,reason:'nonpositive-value',actions:ranked};
 }
 return solve(worlds,menu,budget,[]);
}

// Fit a regularized pairwise log-odds adjustment using two-dispute training
// cases. Apply as an equality potential across pairs in three-dispute worlds.
// No assumption is removed and no future observation is used.
function pairGroup(input,a,b){
 const rows=input.ledger.records;
 const origins=id=>new Set(rows.find(r=>r.reportId===id).witnesses.filter(w=>input.trustedWitnesses.includes(w.id)).map(w=>w.origin));
 const x=origins(a),y=origins(b);
 return [...x].some(o=>y.has(o))?'overlapping-witness':'disjoint-witness';
}
export function fitJoint(episodes,models,build){
 const groups={'overlapping-witness':[],'disjoint-witness':[]};
 for(const ep of episodes){
  const t=build(ep.input,{limit:1024});
  if(!t.complete||t.ids.length!==2)throw Error('Two-dispute training case required');
  const [a,b]=t.ids,ws=weightedCanonical(ep.input,t,models);
  const p=ws.filter(w=>w.assumptions[a]===w.assumptions[b]).reduce((v,w)=>v+w.p,0);
  const y=Number(ep.truthOrigins[a]===ep.truthOrigins[b]);
  groups[pairGroup(ep.input,a,b)].push({p,y});
 }
 const coefficients={};
 for(const [k,rows] of Object.entries(groups)){
  let theta=0;
  for(let i=0;i<30;i++){
   let gradient=-4*theta,hessian=4;
   for(const {p,y} of rows){
    const z=Math.exp(theta)*p/(1-p+Math.exp(theta)*p);
    gradient+=y-z;hessian+=z*(1-z);
   }
   theta=Math.max(-3,Math.min(3,theta+gradient/hessian));
  }
  coefficients[k]={theta,n:rows.length};
 }
 return {version:1,coefficients,observations:episodes.length};
}
export function jointWorlds(input,t,models,joint){
 const ws=weightedCanonical(input,t,models),pairs=[];
 for(let i=0;i<t.ids.length;i++)for(let j=i+1;j<t.ids.length;j++){
  const a=t.ids[i],b=t.ids[j];pairs.push({a,b,theta:joint.coefficients[pairGroup(input,a,b)].theta});
 }
 const out=ws.map(w=>({...w,p:w.p*Math.exp(pairs.reduce((s,{a,b,theta})=>s+theta*Number(w.assumptions[a]===w.assumptions[b]),0))}));
 const total=out.reduce((s,w)=>s+w.p,0);
 if(!(total>0&&Number.isFinite(total)))throw Error('Invalid joint normalizer');
 return out.map(w=>({...w,p:w.p/total}));
}
