// Synthetic research availability calibration. Outcome labels enter training
// only after the query has been attempted. Frozen estimates guide planning.
export const emptyAvailability=()=>({version:1,frozen:false,counts:{},observations:0});
const key=(channel,p)=>channel+'|'+p.toFixed(2);
export function observeAvailability(model,{channel,availability,returned}){
 if(model.frozen||typeof channel!=='string'||!Number.isFinite(availability)||availability<0||availability>1||typeof returned!=='boolean')throw Error('Invalid availability observation');
 const k=key(channel,availability),v=model.counts[k]??={n:0,yes:0};
 v.n++;v.yes+=Number(returned);model.observations++;
}
export function freezeAvailability(model){return {...structuredClone(model),frozen:true};}
export function estimateAvailability(model,channel,p,mode='learned'){
 if(!['declared','learned','conservative'].includes(mode)||!model.frozen||!Number.isFinite(p)||p<0||p>1)throw Error('Invalid estimate');
 if(mode==='declared')return p;
 const {n,yes}=model.counts[key(channel,p)]??{n:0,yes:0};
 const a=1+6*p+yes,b=1+6*(1-p)+n-yes;
 const mean=a/(a+b);
 const sd=Math.sqrt(a*b/((a+b)**2*(a+b+1)));
 return mode==='conservative'?Math.max(0,mean-sd):mean;
}
