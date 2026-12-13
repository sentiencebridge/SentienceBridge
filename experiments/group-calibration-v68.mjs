import {binomialLow} from './selective-calibration-v40.mjs';
// Group-level calibration with explicit diagnostics and strict parameter validation.
// Independence of the supplied groups is an assumption, not established here.
export function assessGroups(probes,rules,{risk=.05,alpha=.05,min=100}={}){
 if(!Array.isArray(probes)||probes.length>10000||!Array.isArray(rules)||rules.length<1||rules.length>16||rules.some(r=>typeof r!=='function')||!Number.isFinite(risk)||risk<=0||risk>=1||!Number.isFinite(alpha)||alpha<=0||alpha>=1||!Number.isSafeInteger(min)||min<1||min>10000)throw Error('invalid bounds');
 const groups=new Map();
 for(const p of probes){
  if(!p||typeof p.group!=='string'||!p.group.length||p.group.length>128||typeof p.correct!=='boolean')throw Error('invalid probe');
  if(!groups.has(p.group))groups.set(p.group,[]);
  groups.get(p.group).push(p);
 }
 const diagnostics=rules.map((rule,index)=>{
  let accepted=0,wrong=0;
  for(const g of groups.values()){
   const a=g.filter(p=>{const v=rule(p);if(typeof v!=='boolean')throw Error('invalid rule result');return v;});
   if(a.length){accepted++;wrong+=Number(a.some(p=>!p.correct));}
  }
  const p=accepted?binomialLow(accepted,wrong,risk):null;
  return Object.freeze({index,accepted,wrong,p,eligible:accepted>=min&&p!==null&&p<=alpha/rules.length});
 });
 const selected=diagnostics.find(d=>d.eligible)?.index??null;
 return Object.freeze({selected,groups:groups.size,diagnostics:Object.freeze(diagnostics),authority:false,unit:'provenance_group'});
}
