import {informationGain} from './metacognitive-learning-v71.mjs';
// Hybrid, delayed-feedback learner: only observed feedback is admissible.
export class Hybrid{
 constructor({reset=true}={}){this.reset=reset;this.rows=new Map();this.pending=new Map();this.changes=0;}
 key(c,a){return c+':'+a;}
 stats(c,a){const r=this.rows.get(this.key(c,a))??[];return {n:r.length,p:(2+r.reduce((s,x)=>s+Number(x.correct),0))/(4+r.length),reward:r.length?r.reduce((s,x)=>s+x.reward,0)/r.length:0};}
 choose(id,c,p,u,cost){if(this.pending.has(id)||this.pending.size>=128)throw Error('invalid pending');const arms=['cheap','deep'];const stats=arms.map(a=>this.stats(c,a));const a=u<.18?arms[u<.09?0:1]:stats[0].n<2?'cheap':stats[1].n<2?'deep':arms[Number((informationGain(p,stats[1].p)-cost.deep+.35*stats[1].reward)>(informationGain(p,stats[0].p)-cost.cheap+.35*stats[0].reward))];this.pending.set(id,{c,a});return a;}
 feedback(id,correct,reward){const x=this.pending.get(id);if(!x||typeof correct!=='boolean'||!Number.isFinite(reward)||reward< -2||reward>1)throw Error('invalid feedback');this.pending.delete(id);const key=this.key(x.c,x.a);let r=[...(this.rows.get(key)??[]),{correct,reward}].slice(-80);if(this.reset&&r.length>=40){const a=r.slice(-40,-12),b=r.slice(-12),mean=z=>z.reduce((s,x)=>s+Number(x.correct),0)/z.length;if(Math.abs(mean(a)-mean(b))>.45){r=b;this.changes++;}}this.rows.set(key,r);}
}
