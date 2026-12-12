// Correlated response availability. Marginals stay fixed while a shared
// uniform draw couples outages. No availability observation changes facts.
import assert from 'node:assert/strict';
export function availabilityMasks(menu,rho){
 assert(menu.length>0&&menu.length<=3&&rho>=0&&rho<=1);
 assert(menu.every(a=>Number.isFinite(a.availability)&&a.availability>0&&a.availability<1));
 const rows=Array.from({length:2**menu.length},(_,mask)=>{
  const returns=Object.fromEntries(menu.map((a,i)=>[a.id,Boolean(mask&(1<<i))]));
  const independent=menu.reduce((p,a)=>p*(returns[a.id]?a.availability:1-a.availability),1);
  const upper=Math.min(1,...menu.filter(a=>returns[a.id]).map(a=>a.availability));
  const lower=Math.max(0,...menu.filter(a=>!returns[a.id]).map(a=>a.availability));
  return {returns,p:(1-rho)*independent+rho*Math.max(0,upper-lower)};
 }).filter(r=>r.p>0);
 assert(Math.abs(rows.reduce((s,r)=>s+r.p,0)-1)<1e-10);
 return rows;
}
export function planBounded(worlds,named,menu,rho,budget,{capacity=512,terminalShortcut=false,skipLeafCache=false}={}){
 assert(Number.isInteger(budget)&&budget>=0&&budget<=3);
 assert(new Set(menu.map(a=>a.id)).size===menu.length);
 assert(menu.every(a=>Number.isFinite(a.cost)&&a.cost>=0));
 const masks=availabilityMasks(menu,rho);
 const wi=new Map(worlds.map((w,i)=>[w,i])),mi=new Map(masks.map((m,i)=>[m,i])),cache=new Map();
 assert(Number.isInteger(capacity)&&capacity>=0&&capacity<=4096);
 let calls=0,expanded=0,hits=0,evictions=0,peak=0,terminal=0,keys=0;
 function solve(ws,ms,actions,left,observed){
  calls++;
  if(terminalShortcut){
   if(ws.every(w=>w.assessment===ws[0]?.assessment)&&ws.length){terminal++;return {id:null,value:1,actions:[]};}
   if(!left||!actions.length){terminal++;return {id:null,value:0,actions:[]};}
  }
  if(skipLeafCache&&left===1){expanded++;return compute(ws,ms,actions,left,observed);}
  keys++;
  const key=JSON.stringify([ws.map(w=>wi.get(w)),ms.map(m=>mi.get(m)),actions.map(a=>a.id),left,observed]);
  if(cache.has(key)){hits++;const v=cache.get(key);cache.delete(key);cache.set(key,v);return v;}
  expanded++;const result=compute(ws,ms,actions,left,observed);
  if(capacity){if(cache.size>=capacity){cache.delete(cache.keys().next().value);evictions++;}cache.set(key,result);peak=Math.max(peak,cache.size);}
  return result;
 }
 function compute(ws,ms,actions,left,observed){
  if(new Set(ws.map(w=>w.assessment)).size===1)return {id:null,value:1,actions:[]};
  if(!left||!actions.length)return {id:null,value:0,actions:[]};
  const total=ws.reduce((s,w)=>s+w.p,0),mass=ms.reduce((s,m)=>s+m.p,0);
  assert(total>0&&mass>0);
  const ranked=actions.map(a=>{
   const success=ms.filter(m=>m.returns[a.id]),failure=ms.filter(m=>!m.returns[a.id]);
   const p=success.reduce((s,m)=>s+m.p,0)/mass,rest=actions.filter(b=>b.id!==a.id),groups=new Map();
   for(const w of ws){
    const o=w.assumptions[a.id],match=observed.find(id=>w.assumptions[id]===o);
    const label=named.includes(o)?o:match?'shared:'+match:'anonymous:new';
    if(!groups.has(label))groups.set(label,[]);groups.get(label).push(w);
   }
   const branches=success.length?[...groups].map(([origin,g])=>({origin,probability:g.reduce((s,w)=>s+w.p,0)/total,plan:solve(g,success,rest,left-1,[...observed,a.id])})):[];
   const unavailable=failure.length?solve(ws,failure,rest,left-1,observed):null;
   const expected=p*branches.reduce((s,b)=>s+b.probability*b.plan.value,0)+(1-p)*(unavailable?.value??0)-a.cost;
   return {id:a.id,p,expected,branches,unavailable};
  }).sort((a,b)=>b.expected-a.expected||a.id.localeCompare(b.id));
  return {id:ranked[0].expected>1e-12?ranked[0].id:null,value:Math.max(0,ranked[0].expected),actions:ranked};
 }
 return {plan:solve(worlds,masks,menu,budget,[]),calls,expanded,hits,evictions,peak,terminal,keys};
}
