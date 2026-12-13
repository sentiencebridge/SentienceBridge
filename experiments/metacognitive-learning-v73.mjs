import {Hybrid} from './metacognitive-learning-v72.mjs';
// Compare two predeclared windows of Bernoulli errors. The bound assumes independent samples;
// repeated online tests and adaptive selection mean this is not a global false-alarm guarantee.
export class Adaptive extends Hybrid{
 constructor({detect=true,alpha=.05}={}){super({reset:false});if(!(alpha>0&&alpha<1))throw Error('alpha');this.detect=detect;this.alpha=alpha;this.epoch=new Map();this.stale=0;}
 choose(id,c,p,u,cost){if(!Number.isSafeInteger(id)||id<0||!['agree','conflict'].includes(c)||!Number.isFinite(u)||u<0||u>=1||!Number.isFinite(p)||p<=0||p>=1)throw Error('invalid choice');const a=super.choose(id,c,p,u,cost);this.pending.get(id).epoch=this.epoch.get(this.key(c,a))??0;return a;}
 feedback(id,correct,reward){const x=this.pending.get(id);if(!x||typeof correct!=='boolean'||!Number.isFinite(reward)||reward< -2||reward>1)throw Error('invalid feedback');const key=this.key(x.c,x.a);if(x.epoch!==(this.epoch.get(key)??0)){this.pending.delete(id);this.stale++;return;}super.feedback(id,correct,reward);const r=this.rows.get(key);if(this.detect&&r.length>=48){const a=r.slice(-48,-16),b=r.slice(-16),mean=z=>z.reduce((s,x)=>s+Number(x.correct),0)/z.length,threshold=Math.sqrt(.5*(1/a.length+1/b.length)*Math.log(2/this.alpha));if(Math.abs(mean(a)-mean(b))>threshold){this.rows.set(key,b);this.epoch.set(key,x.epoch+1);this.changes++;}}}
}
