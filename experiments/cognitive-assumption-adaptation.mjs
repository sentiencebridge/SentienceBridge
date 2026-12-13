// Online availability correction. The frozen historical model is never
// altered. Observed returns affect future decisions, not evidence conclusions.
import {estimateAvailability} from './cognitive-assumption-availability.mjs';
const clip=x=>Math.max(.02,Math.min(.98,x));
export const emptyAdaptation=()=>({version:1,channels:{},observations:0});
export function predictAdaptive(base,state,channel,p,mode){
 const prior=estimateAvailability(base,channel,p,'learned');
 if(mode==='declared')return p;
 if(mode==='frozen')return prior;
 if(!['cumulative','recent','recent-blend'].includes(mode))throw Error('Unknown adaptation mode');
 const s=state.channels[channel]??{sum:0,n:0};
 const delta=s.sum/(s.n+3);
 const updated=clip(prior+delta);
 return mode==='recent-blend'?.8*updated+.2*p:updated;
}
export function observeAdaptive(base,state,action,returned,mode){
 if(!['cumulative','recent','recent-blend'].includes(mode))throw Error('Nonadaptive mode');
 if(typeof returned!=='boolean'||typeof action.channel!=='string')throw Error('Invalid outcome');
 const prior=estimateAvailability(base,action.channel,action.availability,'learned');
 const s=state.channels[action.channel]??={sum:0,n:0};
 const decay=mode==='cumulative'?1:.80;
 s.sum=decay*s.sum+Number(returned)-prior;
 s.n=decay*s.n+1;
 state.observations++;
}
