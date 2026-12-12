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
export function planCanonical(input,table,models,menu,{budget=2,mode='lookahead'}={}){
 if(!['lookahead','myopic'].includes(mode)||!Number.isInteger(budget)||budget<0||budget>3)throw Error('Invalid settings');
 if(!table.complete)return {id:null,value:0,reason:table.reason,actions:[]};
 if(new Set(menu.map(a=>a.id)).size!==menu.length||menu.some(a=>!table.ids.includes(a.id)||!Number.isFinite(a.cost)||a.cost<0||!Number.isFinite(a.availability)||a.availability<0||a.availability>1))throw Error('Invalid menu');
 const worlds=weightedCanonical(input,table,models);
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
