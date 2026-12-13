// Finite Bayesian filter over the shared-outage mixture parameter rho.
// An action trace supplies only observed return bits. Unqueried sources
// are marginalized, never filled from simulator truth.
import assert from 'node:assert/strict';
import {availabilityMasks} from './cognitive-correlated-availability.mjs';
export const GRID=Object.freeze([0,.1875,.375,.5625,.75,.95]);
export const uniform=()=>GRID.map(()=>1/GRID.length);
export function predictiveMean(weights){
 assert(weights.length===GRID.length&&weights.every(p=>Number.isFinite(p)&&p>=0)&&Math.abs(weights.reduce((a,b)=>a+b,0)-1)<1e-10);
 return weights.reduce((s,p,i)=>s+p*GRID[i],0);
}
export function predictive(weights,hazard=0){
 predictiveMean(weights);assert(hazard>=0&&hazard<=1);
 return weights.map(p=>(1-hazard)*p+hazard/GRID.length);
}
export function traceLikelihood(menu,rho,trace){
 assert(new Set(trace.map(t=>t.id)).size===trace.length);
 assert(trace.every(t=>menu.some(a=>a.id===t.id)&&typeof t.returned==='boolean'));
 return availabilityMasks(menu,rho).filter(m=>trace.every(t=>m.returns[t.id]===t.returned)).reduce((s,m)=>s+m.p,0);
}
export function update(weights,menu,trace){
 predictiveMean(weights);
 const unnormalized=weights.map((p,i)=>p*traceLikelihood(menu,GRID[i],trace));
 const mass=unnormalized.reduce((a,b)=>a+b,0);assert(mass>0);
 return unnormalized.map(p=>p/mass);
}
export function policyIndex(weights){
 const mean=predictiveMean(weights);
 return GRID.reduce((best,v,i)=>Math.abs(v-mean)<Math.abs(GRID[best]-mean)?i:best,0);
}
