// Retrospective adaptive sampling design over V28 conditional utilities.
// Utility table is estimated on already inspected roots; no out-of-sample claim.
import {countWeights} from './reciprocal-calibration-counts.mjs';
export function adaptiveDesign(regimes,cost,horizon=8){
 if(regimes.length<1||!Number.isFinite(cost)||cost<0||![4,8].includes(horizon))throw Error('Invalid design');
 const priors=regimes.map(r=>r.prior??1/regimes.length);
 if(priors.some(p=>!(p>0&&Number.isFinite(p)))||Math.abs(priors.reduce((a,b)=>a+b,0)-1)>1e-9)throw Error('Invalid prior');
 const states=new Map();
 function solve(n,k){
  const key=n+':'+k;if(states.has(key))return states.get(key);
  const weights=regimes.map((r,i)=>countWeights(n,r.accuracy)[k]*priors[i]);
  const mass=weights.reduce((a,b)=>a+b,0);if(!(mass>0))throw Error('Impossible state');
  const posterior=weights.map(w=>w/mass);
  const average=f=>regimes.reduce((s,r,i)=>s+posterior[i]*f(r),0);
  const options=[{action:'no_check',value:average(r=>r.baseline)},{action:'fixed',value:average(r=>r.fixed)}];
  if(n)options.push({action:'calibrated',value:average(r=>r.counts[n][k])});
  if(n<horizon){
   let value=-4*cost;
   for(let j=0;j<=4;j++)value+=average(r=>countWeights(4,r.accuracy)[j])*solve(n+4,k+j).value;
   options.push({action:'sample',value});
  }
  const best=options.reduce((a,b)=>b.value>a.value+1e-10?b:a);
  const row={n,k,...best,posterior,options};states.set(key,row);return row;
 }
 const start=solve(0,0);
 function evaluate(r,n=0,k=0){
  const s=states.get(n+':'+k)||solve(n,k);
  if(s.action==='sample'){
   let utility=-4*cost,samples=4;
   for(let j=0;j<=4;j++){const p=countWeights(4,r.accuracy)[j],v=evaluate(r,n+4,k+j);utility+=p*v.utility;samples+=p*v.samples;}
   return {utility,samples};
  }
  return {utility:s.action==='fixed'?r.fixed:s.action==='no_check'?r.baseline:r.counts[n][k],samples:0};
 }
 const perRegime=regimes.map(r=>({accuracy:r.accuracy,...evaluate(r)}));
 return {start,states:[...states.values()],perRegime,meanUtility:perRegime.reduce((s,r,i)=>s+r.utility*priors[i],0),meanSamples:perRegime.reduce((s,r,i)=>s+r.samples*priors[i],0)};
}
