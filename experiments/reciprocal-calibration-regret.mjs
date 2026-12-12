// Evaluate fixed candidate policies under all grid priors; randomize only
// before a calibration episode, not as a function of hidden truth.
import assert from 'node:assert/strict';
export function simplex(n,steps){
 assert(Number.isInteger(n)&&n>0&&Number.isInteger(steps)&&steps>0);
 const out=[];
 function rec(a,left){if(a.length===n-1){out.push([...a,left].map(x=>x/steps));return;}for(let i=0;i<=left;i++)rec([...a,i],left-i);}
 rec([],steps);return out;
}
export function regretDesign(policies,steps=20){
 assert(policies.length&&policies.every(p=>p.values.length===3&&p.values.every(Number.isFinite)));
 // Regret against the best candidate is convex in the evaluation prior;
 // maximum over the entire simplex occurs at one of its vertices.
 const best=Array.from({length:3},(_,i)=>Math.max(...policies.map(p=>p.values[i])));
 const scored=simplex(policies.length,steps).map(weights=>{
  const values=best.map((_,i)=>policies.reduce((s,p,j)=>s+p.values[i]*weights[j],0));
  return {weights,values,worstRegret:Math.max(...best.map((b,i)=>b-values[i]))};
 });
 const compare=(a,b)=>a.worstRegret-b.worstRegret;
 return {best,mixed:scored.sort(compare)[0],pure:scored.filter(r=>r.weights.some(w=>w===1)).sort(compare)[0]};
}
