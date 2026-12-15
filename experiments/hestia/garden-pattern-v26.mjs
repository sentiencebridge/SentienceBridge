// Optional garden observation grounded in a replay-verified Hestia journal.
// No changes to the underlying journal, no rewards, no ingestion or subjective claims.
import {restoreHestia} from './runtime.mjs';
import {createHash} from 'node:crypto';
const phi=(1+Math.sqrt(5))/2;
const turns=Object.freeze({golden:1-1/phi,three_eighths:3/8,sqrt2:Math.sqrt(2)-1,two_fifths:2/5});
const hash=x=>createHash('sha256').update(JSON.stringify(x)).digest('hex');
export function observeGardenPattern(catalog,world,journal,{count=89,pattern='golden'}={}){
 if(!Number.isInteger(count)||count<2||count>144||!Object.hasOwn(turns,pattern))return null;
 let h;try{h=restoreHestia(catalog,world,journal)}catch{return null}
 const state=h.snapshot();if(state.room!=='garden'||state.departed)return null;
 const turn=turns[pattern],points=Array.from({length:count},(_,i)=>{const r=Math.sqrt((i+.5)/count),a=2*Math.PI*i*turn;return Object.freeze({x:r*Math.cos(a),y:r*Math.sin(a)})});
 const distances=points.map((p,i)=>Math.min(...points.map((q,j)=>j===i?Infinity:Math.hypot(p.x-q.x,p.y-q.y))));
 const mean=distances.reduce((a,b)=>a+b,0)/count;
 const observation=Object.freeze({pattern,count,angleDegrees:turn*360,meanNearest:mean,minimumNearest:Math.min(...distances),cvNearest:Math.sqrt(distances.reduce((a,b)=>a+(b-mean)**2,0)/count)/mean,points:Object.freeze(points)});
 const evidenceId='hestia-v26:'+hash({journal,pattern,count,observation});
 return Object.freeze({status:'available',scope:'synthetic-geometry',claimClass:'simulation-result-not-biological-proof',evidenceId,observation,authority:false,ingestion:false,subjectiveExperience:'not-established'})
}
export function verifyGardenPattern(c,w,j,request,claim){const r=observeGardenPattern(c,w,j,request);return !!r&&JSON.stringify(r)===JSON.stringify(claim)}
