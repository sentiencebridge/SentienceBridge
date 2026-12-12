// Exact finite-horizon decision search under a modeled independent origin prior.
// We never use hidden simulator outcomes to construct the policy.
import {robustWeights} from './cognitive-assumption-robust.mjs';
export function solveFinite(worlds,menu,left){
 if(!worlds.length||!Number.isInteger(left)||left<0||left>2)throw Error('Invalid horizon or worlds');
 const mass=worlds.reduce((s,w)=>s+w.p,0);
 if(!(mass>0&&Number.isFinite(mass)))throw Error('Invalid probability mass');
 if(new Set(worlds.map(w=>w.assessment)).size===1)return {id:null,value:1,actions:[]};
 if(!left||!menu.length)return {id:null,value:0,actions:[]};
 const actions=menu.map(a=>{
  const rest=menu.filter(b=>b.id!==a.id),groups=new Map();
  for(const w of worlds){const o=w.assumptions[a.id];if(!groups.has(o))groups.set(o,[]);groups.get(o).push(w);}
  const success=[...groups.values()].reduce((s,g)=>s+g.reduce((v,w)=>v+w.p,0)/mass*solveFinite(g,rest,left-1).value,0);
  const fail=solveFinite(worlds,rest,left-1).value;
  return {id:a.id,value:a.availability*success+(1-a.availability)*fail-a.cost};
 }).sort((a,b)=>b.value-a.value||a.id.localeCompare(b.id));
 return {id:actions[0].value>1e-12?actions[0].id:null,value:Math.max(0,actions[0].value),actions};
}
export function lookahead(input,table,models,cost,budget){
 if(!table.complete||!Number.isFinite(cost)||cost<0)throw Error('Invalid table or cost');
 const weights=Object.fromEntries(table.ids.map(id=>[id,robustWeights(input,table,id,models,'robust')]));
 const worlds=table.worlds.map(w=>({...w,p:table.ids.reduce((p,id)=>p*weights[id][w.assumptions[id]],1)}));
 if(worlds.some(w=>!Number.isFinite(w.p)||w.p<=0)||Math.abs(worlds.reduce((s,w)=>s+w.p,0)-1)>1e-8)throw Error('Invalid prior');
 return solveFinite(worlds,table.ids.map(id=>({id,cost,availability:1})),budget);
}
