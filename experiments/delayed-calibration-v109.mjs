import {freshRisk} from './fresh-risk-v108.mjs';
// Bounded prequential calibration, observed feedback only; assumes trusted labels.
export function estimate(rows,task,now,window=128){if(!Array.isArray(rows)||rows.length>4096||typeof task!=='string'||!Number.isSafeInteger(now)||!Number.isSafeInteger(window)||window<1||window>4096)throw Error('bounds');const ids=new Set();let n=0,wrong=0,asOf=-1;for(const r of rows){if(!r||typeof r.id!=='string'||ids.has(r.id)||typeof r.task!=='string'||!Number.isSafeInteger(r.predictedAt)||!Number.isSafeInteger(r.labelAt)||r.labelAt<r.predictedAt||typeof r.correct!=='boolean')throw Error('record');ids.add(r.id);if(r.task===task&&r.labelAt<=now&&r.predictedAt>=now-window){n++;wrong+=Number(!r.correct);asOf=Math.max(asOf,r.labelAt);}}return {n,wrong,task,asOf};}
export function decideFromHistory(e,rows,task,now,window=128){return freshRisk(e,estimate(rows,task,now,window),{task,now,maxAge:window});}
// V110: fixed maturity horizon, so fast successful labels cannot hide slow failures.
// A missing mature label blocks decisions rather than silently disappearing from the denominator.
export function estimateMatured(rows,task,now,{window=256,delay=32}={}){
 if(!Array.isArray(rows)||rows.length>4096||typeof task!=='string'||!task||!Number.isSafeInteger(now)||now<0||!Number.isSafeInteger(window)||window<1||window>4096||!Number.isSafeInteger(delay)||delay<0||delay>window)throw Error('bounds');
 const ids=new Set();let n=0,wrong=0,pending=0,asOf=-1;
 for(const r of rows){if(!r||typeof r.id!=='string'||!r.id||ids.has(r.id)||typeof r.task!=='string'||!Number.isSafeInteger(r.predictedAt)||r.predictedAt<0||r.predictedAt>now)throw Error('record');ids.add(r.id);
 const absent=r.labelAt===null&&r.correct===null;
 if(!absent&&(!Number.isSafeInteger(r.labelAt)||r.labelAt<r.predictedAt||typeof r.correct!=='boolean'))throw Error('label');
 if(r.task!==task||r.predictedAt<now-window||r.predictedAt>now-delay)continue;
 if(absent||r.labelAt>now){pending++;continue;}
 n++;wrong+=Number(!r.correct);asOf=Math.max(asOf,r.labelAt);
 }
 return {n,wrong,pending,task,asOf};
}
export function decideMatured(e,rows,task,now,options={}){
 const c=estimateMatured(rows,task,now,options);
 if(c.pending)return {decision:'abstain',reason:'incomplete_mature_cohort',authority:false};
 return freshRisk(e,c,{task,now,maxAge:options.window??256});
}
