// V98: calibrated self-monitoring. Calibration labels are obtained only after prediction.
export class SelfMonitor98{
 constructor(){this.bins=Array.from({length:10},()=>({correct:1,total:2}));this.pending=new WeakMap();}
 predict(p){if(typeof p!=='number'||!Number.isFinite(p)||p<0||p>1)throw Error('probability');const choice=p>=.5,raw=Math.max(p,1-p),i=Math.min(9,Math.floor(raw*10)),b=this.bins[i],learned=b.correct/b.total,weight=Math.min(.85,Math.max(0,(b.total-2)/(b.total+30))),confidence=raw*(1-weight)+learned*weight;const r=Object.freeze({choice,raw,confidence});this.pending.set(r,i);return r;}
 feedback(r,truth){if(typeof truth!=='boolean'||!this.pending.has(r))return false;const i=this.pending.get(r);this.pending.delete(r);const b=this.bins[i];b.correct=1+.99*(b.correct-1)+Number(r.choice===truth);b.total=2+.99*(b.total-2)+1;return true;}
}
