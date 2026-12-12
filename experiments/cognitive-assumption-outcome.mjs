// Learn outcome likelihoods only for choosing a resolution request.
// Never remove an assumption environment based on its learned probability.
import {resolutionFeatures,chooseResolution} from './cognitive-assumption-value.mjs';
const add=(model,key,success)=>{const x=model.counts[key]??={n:0,yes:0};x.n++;x.yes+=Number(success);};
export const emptyOutcomeModel=()=>({version:1,frozen:false,counts:{},observations:0});
function groupsFor(input,table,id){
 const row=input.ledger.records.find(r=>r.reportId===id);
 const packets=[{observations:input.initial,events:input.initialEvents},...input.history];
 const obs=packets.flatMap(p=>p.observations),declared=obs.find(m=>m.id===id)?.origin;
 const disputed=new Set(input.ledger.records.filter(r=>r.status==='disputed').map(r=>r.reportId));
 const known=new Set(obs.filter(m=>!disputed.has(m.id)).map(m=>m.origin||m.source));
 const audited=new Set(packets.flatMap(p=>p.events).filter(e=>e.kind==='audit').map(e=>e.origin));
 const claims=new Set(row.witnesses.filter(w=>input.trustedWitnesses.includes(w.id)).map(w=>w.origin));
 const explicit=new Set([...obs.map(m=>m.origin||m.source),...audited,...input.ledger.records.flatMap(r=>r.witnesses.map(w=>w.origin))]);
 const map=new Map();
 for(const origin of table.domain){
  const novel=!explicit.has(origin),witness=claims.has(origin),self=origin===declared,base=known.has(origin),audit=audited.has(origin);
  const coarse=witness?'witness':novel?'novel':'other';
  const key=coarse+'|'+Number(self)+'|'+Number(base)+'|'+Number(audit);
  if(!map.has(key))map.set(key,{key,coarse,origins:[]});
  map.get(key).origins.push(origin);
 }
 return [...map.values()];
}
export function observeOutcome(model,input,table,id,actual){
 if(model.frozen)throw Error('Model frozen');
 const groups=groupsFor(input,table,id);
 if(!groups.some(g=>g.origins.includes(actual)))throw Error('Training identity outside table');
 const coarse=new Map();
 for(const g of groups){
  const hit=g.origins.includes(actual);
  add(model,'fine:'+g.key,hit);
  coarse.set(g.coarse,(coarse.get(g.coarse)||false)||hit);
 }
 for(const [k,hit] of coarse)add(model,'coarse:'+k,hit);
 model.observations++;
}
export function freezeOutcome(model){return {...structuredClone(model),frozen:true};}
export function outcomeWeights(input,table,id,model,mode='learned'){
 const groups=groupsFor(input,table,id);
 if(mode==='learned'&&!model?.frozen)throw Error('Frozen model required');
 const scored=groups.map(g=>{
  let weight=1;
  if(mode==='witness')weight=g.coarse==='witness'?4:1;
  if(mode==='learned'){
   const c=model.counts['coarse:'+g.coarse]??{n:0,yes:0};
   const f=model.counts['fine:'+g.key]??{n:0,yes:0};
   const prior=(c.yes+1)/(c.n+2);
   weight=(f.yes+8*prior)/(f.n+8);
  }
  return {...g,weight};
 });
 const total=scored.reduce((s,g)=>s+g.weight,0);
 return Object.fromEntries(scored.flatMap(g=>g.origins.map(o=>[o,g.weight/total/g.origins.length])));
}
export function chooseOutcome(input,table,model,mode){
 const features=resolutionFeatures(table);
 if(!features.length||features[0].before<1e-12)return {id:null,features,reason:'already-invariant-or-unavailable'};
 if(mode==='uniform')return chooseResolution(table,{},'invariance');
 const ranked=features.map(f=>{
  const weights=mode==='bounded-uniform'?Object.fromEntries(f.outcomes.map(o=>[o.origin,o.worlds/table.worlds.length])):outcomeWeights(input,table,f.id,model,mode);
  return {...f,weights,expectedSuccess:f.outcomes.reduce((s,o)=>s+Number(o.invariant)*(weights[o.origin]??0),0)};
 }).sort((a,b)=>b.expectedSuccess-a.expectedSuccess||b.informationGain-a.informationGain);
 if(ranked[0].expectedSuccess<=1e-12)return {id:null,features:ranked,reason:'no-single-resolution-can-settle'};
 return {id:ranked[0].id,features:ranked,reason:mode};
}
