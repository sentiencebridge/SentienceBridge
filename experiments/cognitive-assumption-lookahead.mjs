// Bounded counterfactual research planning. Simulations never modify evidence.
import {robustWeights} from './cognitive-assumption-robust.mjs';
export function planResearch(input,table,models,menu,{budget=2,mode='lookahead'}={}){
 if(!['lookahead','myopic','forced'].includes(mode)||!Number.isInteger(budget)||budget<0||budget>2)throw Error('Invalid planner settings');
 if(!table.complete)return {id:null,value:0,reason:table.reason,actions:[]};
 if(new Set(menu.map(a=>a.id)).size!==menu.length||menu.some(a=>!table.ids.includes(a.id)||!Number.isFinite(a.cost)||a.cost<0||!Number.isFinite(a.availability)||a.availability<0||a.availability>1))throw Error('Invalid menu');
 const weights=Object.fromEntries(table.ids.map(id=>[id,robustWeights(input,table,id,models,'robust')]));
 const worlds=table.worlds.map(w=>({...w,p:table.ids.reduce((p,id)=>p*weights[id][w.assumptions[id]],1)}));
 function solve(ws,actions,left){
  const invariant=new Set(ws.map(w=>w.assessment)).size===1;
  if(invariant||!left||!actions.length)return {id:null,value:Number(invariant),reason:invariant?'invariant':'budget-or-menu',actions:[]};
  const total=ws.reduce((s,w)=>s+w.p,0);
  const ranked=actions.map(a=>{
   const rest=actions.filter(b=>b.id!==a.id),groups=new Map();
   for(const w of ws){const o=w.assumptions[a.id];if(!groups.has(o))groups.set(o,[]);groups.get(o).push(w);}
   const childBudget=mode==='lookahead'?left-1:0;
   const branches=[...groups].map(([origin,group])=>({origin,probability:group.reduce((s,w)=>s+w.p,0)/total,plan:solve(group,rest,childBudget)}));
   const unavailable=solve(ws,rest,childBudget);
   const expected=a.availability*branches.reduce((s,b)=>s+b.probability*b.plan.value,0)+(1-a.availability)*unavailable.value-a.cost;
   return {id:a.id,expected,cost:a.cost,availability:a.availability,branches,unavailable};
  }).sort((a,b)=>b.expected-a.expected||a.id.localeCompare(b.id));
  const best=ranked[0];
  if(mode!=='forced'&&best.expected<=1e-12)return {id:null,value:0,reason:'nonpositive-value',actions:ranked};
  return {id:best.id,value:best.expected,reason:mode,actions:ranked};
 }
 return solve(worlds,menu,budget);
}
