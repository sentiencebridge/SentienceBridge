// Robust probability estimates for investigation only. Contamination
// augmentation is synthetic; no probability ever removes a possible world.
import {outcomeWeights as originalWeights} from './cognitive-assumption-outcome.mjs';
import {resolutionFeatures,chooseResolution} from './cognitive-assumption-value.mjs';
export function robustWeights(input,table,id,models,mode){
 const uniform=Object.fromEntries(table.domain.map(o=>[o,1/table.domain.length]));
 if(mode==='uniform')return uniform;
 const model=mode==='augmented'||mode==='robust'?models.augmented:models.original;
 const base=originalWeights(input,table,id,model,'learned');
 const floor=mode==='floor'||mode==='robust'?.15:0;
 return Object.fromEntries(table.domain.map(o=>[o,(1-floor)*base[o]+floor*uniform[o]]));
}
export function chooseRobust(input,table,models,mode){
 if(!['uniform','learned','floor','augmented','robust','robust-cost'].includes(mode))throw Error('Unknown policy');
 const features=resolutionFeatures(table);
 if(!features.length||features[0].before<1e-12)return {id:null,features,reason:'already-invariant-or-unavailable'};
 if(mode==='uniform')return chooseResolution(table,{},'invariance');
 const ranked=features.map(f=>{
  const weights=robustWeights(input,table,f.id,models,mode==='robust-cost'?'robust':mode);
  return {...f,weights,expectedSuccess:f.outcomes.reduce((s,o)=>s+Number(o.invariant)*(weights[o.origin]??0),0)};
 }).sort((a,b)=>b.expectedSuccess-a.expectedSuccess||b.informationGain-a.informationGain);
 // Explicit one-request cost, in units of successful final assessments.
 const cost=mode==='robust-cost'?.15:0;
 if(ranked[0].expectedSuccess<=cost+1e-12)return {id:null,features:ranked,reason:'expected-value-below-cost'};
 return {id:ranked[0].id,features:ranked,reason:mode};
}
