import {planTwo} from './adaptive-planning-v112.mjs';
// Bounded Bayesian updates: repeat source groups are not treated as independent.
export function revise(prior,observations){
 if(!Array.isArray(prior)||prior.length<2||prior.length>128||prior.some(x=>!Number.isFinite(x)||x<0)||Math.abs(prior.reduce((a,b)=>a+b,0)-1)>1e-8||!Array.isArray(observations)||observations.length>128)throw Error('bounds');
 const seen=new Set();let p=prior.slice();
 for(const o of observations){if(!o||typeof o.group!=='string'||!o.group||seen.has(o.group)||typeof o.positive!=='boolean'||!Array.isArray(o.likelihood)||o.likelihood.length!==p.length||o.likelihood.some(x=>!Number.isFinite(x)||x<0||x>1))return {posterior:null,reason:'invalid_or_dependent_evidence',authority:false};seen.add(o.group);
 const q=p.map((x,i)=>x*(o.positive?o.likelihood[i]:1-o.likelihood[i]));const z=q.reduce((a,b)=>a+b,0);if(z<=1e-12)return {posterior:null,reason:'model_conflict',authority:false};p=q.map(x=>x/z);}
 return {posterior:p,reason:'updated',authority:false};
}
export function reviseAndPlan(prior,observations,experiments,budget){const r=revise(prior,observations);return {...r,plan:r.posterior?planTwo(r.posterior,experiments,budget):null};}