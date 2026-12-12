// Discounted expert aggregation for research availability. All experts
// receive identical feedback from attempted queries only; no counterfactual
// outcomes or environment labels enter the learner.
import {emptyAdaptation,predictAdaptive,observeAdaptive} from './cognitive-assumption-adaptation.mjs';
export const EXPERTS=['declared','frozen','cumulative','recent','recent-blend'];
export function emptyMeta(){
 return {version:1,observations:0,losses:{},experts:Object.fromEntries(EXPERTS.map(e=>[e,emptyAdaptation()]))};
}
export function expertForecast(base,state,channel,p,mode){
 if(!['meta-global','meta-channel'].includes(mode))throw Error('Invalid meta mode');
 const key=mode==='meta-global'?'all':channel;
 const losses=state.losses[key]??EXPERTS.map(()=>0);
 const scores=losses.map(l=>Math.exp(-2*l)),total=scores.reduce((a,b)=>a+b,0);
 const weights=scores.map(w=>.9*w/total+.1/EXPERTS.length);
 const predictions=EXPERTS.map(e=>predictAdaptive(base,state.experts[e],channel,p,e));
 return {prediction:predictions.reduce((s,p,i)=>s+p*weights[i],0),weights,predictions,key};
}
export function observeMeta(base,state,action,returned,mode){
 if(typeof returned!=='boolean')throw Error('Invalid outcome');
 const f=expertForecast(base,state,action.channel,action.availability,mode);
 const prior=state.losses[f.key]??EXPERTS.map(()=>0);
 state.losses[f.key]=prior.map((l,i)=>.9*l+(f.predictions[i]-Number(returned))**2);
 for(const e of EXPERTS.filter(e=>!['declared','frozen'].includes(e)))observeAdaptive(base,state.experts[e],action,returned,e);
 state.observations++;
}
