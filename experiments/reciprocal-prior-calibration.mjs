// Reweight planning probabilities without deleting any admissible world.
export function mixturePrior(table,weights,alpha,novelScale){
 if(!table.complete||!table.worlds.length||!Number.isFinite(alpha)||alpha<0||alpha>1||!Number.isFinite(novelScale)||novelScale<=0)throw Error('Invalid prior parameters');
 const novel=new Set(table.domain.slice(table.domain.length-table.ids.length));
 const marginals=Object.fromEntries(table.ids.map(id=>{
  const values=table.domain.map(o=>((1-alpha)*weights[id][o]+alpha/table.domain.length)*(novel.has(o)?novelScale:1));
  if(values.some(p=>!Number.isFinite(p)||p<=0))throw Error('Nonpositive marginal');
  const total=values.reduce((a,b)=>a+b,0);
  return [id,Object.fromEntries(table.domain.map((o,i)=>[o,values[i]/total]))];
 }));
 const worlds=table.worlds.map(w=>({...w,p:table.ids.reduce((p,id)=>p*marginals[id][w.assumptions[id]],1)}));
 if(Math.abs(worlds.reduce((a,w)=>a+w.p,0)-1)>1e-9)throw Error('Prior mass mismatch');
 return worlds;
}
// Anonymous names are exchangeable; evaluate the probability of the
// observable identity pattern, not the arbitrary representative slot.
export function patternKey(table,assignment){
 const novel=new Set(table.domain.slice(table.domain.length-table.ids.length)),aliases=new Map();
 return JSON.stringify(table.ids.map(id=>{
  const o=assignment[id];
  if(!novel.has(o))return ['named',o];
  if(!aliases.has(o))aliases.set(o,aliases.size);
  return ['anonymous',aliases.get(o)];
 }));
}
export function patternProbabilities(table,worlds){
 const result=new Map();
 for(const w of worlds){const k=patternKey(table,w.assumptions);result.set(k,(result.get(k)||0)+w.p);}
 return result;
}
export function priorScores(table,worlds,actual){
 const probs=patternProbabilities(table,worlds),target=patternKey(table,actual);
 if(!probs.has(target))throw Error('True pattern missing');
 return {logLoss:-Math.log(probs.get(target)),brier:[...probs].reduce((s,[k,p])=>s+(p-Number(k===target))**2,0)};
}
