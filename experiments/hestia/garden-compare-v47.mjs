import {sweepDirection} from './garden-compare-v33.mjs';

// Recompute evidence in Hestia. Leave out each count once to expose fragile trends.
export function sensitivity(c,w,j,counts,pair){
 if(!Array.isArray(counts)||counts.length<3||counts.length>8||
    !Array.from(counts).every(n=>Number.isInteger(n)&&n>=2&&n<=144)||
    !Array.isArray(pair)||pair.length!==2||!Array.from(pair).every(x=>typeof x==='string'))return null;
 const data=sweepDirection(c,w,j,counts,pair);
 if(!data)return null;
 const delta=data.claims.map(c=>c.spacingDelta);
 const medians=delta.map((_,i)=>{
  const sorted=delta.filter((_,k)=>k!==i).sort((a,b)=>a-b);
  const mid=Math.floor(sorted.length/2);
  return sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2;
 });
 const stable=Math.sign(data.medianDelta)!==0&&medians.every(v=>Math.sign(v)===Math.sign(data.medianDelta));
 return Object.freeze({...data,omissionMedians:Object.freeze(medians),stable});
}
