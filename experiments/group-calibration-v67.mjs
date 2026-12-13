import {calibrateRules} from './selective-calibration-v40.mjs';
// Calibrate on independent provenance groups, not repeated probes.
// A group fails if any accepted probe fails; this is group-level risk only.
export function calibrateGroups(probes,rules,options={}){
 if(!Array.isArray(probes)||probes.length>10000||!Array.isArray(rules)||rules.length<1||rules.length>16||rules.some(r=>typeof r!=='function'))throw Error('bounds');
 const groups=new Map();
 for(const p of probes){
  if(!p||typeof p.group!=='string'||!p.group.length||p.group.length>128||typeof p.correct!=='boolean')throw Error('invalid labeled group');
  if(!groups.has(p.group))groups.set(p.group,[]);
  groups.get(p.group).push(p);
 }
 const units=[...groups.values()].map(g=>({g}));
 // Each candidate uses the same family-wise correction as V40.
 const rows=units.map(({g})=>({accepted:rules.map(r=>g.filter(r))}));
 const wrapped=rules.map((_,i)=>u=>u.index===i&&u.accepted);
 // V40 uses a shared row array, one candidate's groups per index.
 const expanded=rows.flatMap(({accepted})=>accepted.map((a,index)=>({index,accepted:a.length>0,correct:a.every(x=>x.correct)})));
 if(expanded.length>10000)throw Error('expanded bounds');
 const selected=calibrateRules(expanded,wrapped,options);
 return Object.freeze({selected,groups:groups.size,authority:false,unit:'provenance_group'});
}
