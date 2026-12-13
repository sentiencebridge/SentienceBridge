import {informationGain} from './metacognitive-learning-v71.mjs';
// Discount feedback by age at decision time, not arrival order. No access to unselected outcomes.
export class Discount76{
 constructor(){this.pending=new Map();this.rows=new Map();this.clock=0;this.changes=0;this.stale=0;}
 key(c,a){return c+':'+a;}
 stats(c,a){let n=0,yes=0,reward=0;for(const x of this.rows.get(this.key(c,a))??[]){const w=Math.pow(.985,Math.max(0,this.clock-x.id));n+=w;yes+=w*Number(x.correct);reward+=w*x.reward;}return {p:(2+yes)/(4+n),n,reward:n?reward/n:0};}
 choose(id,c,p,u,cost){if(!Number.isInteger(id)||id<this.clock||this.pending.has(id)||this.pending.size>=128||!['agree','conflict'].includes(c))throw Error('invalid decision');this.clock=id;const arms=['cheap','deep'],s=arms.map(a=>this.stats(c,a));const score=(x,a)=>informationGain(p,x.p)-cost[a]+.35*x.reward+.06/Math.sqrt(1+x.n);const a=u<.18?arms[u<.09?0:1]:arms[Number(score(s[1],arms[1])>score(s[0],arms[0]))];this.pending.set(id,{c,a});return a;}
 feedback(id,correct,reward){const x=this.pending.get(id);if(!x||typeof correct!=='boolean'||!Number.isFinite(reward)||reward< -2||reward>1)throw Error('invalid feedback');this.pending.delete(id);const k=this.key(x.c,x.a);this.rows.set(k,[...(this.rows.get(k)??[]),{id,correct,reward}].filter(r=>this.clock-r.id<=512).sort((a,b)=>a.id-b.id).slice(-256));}
}
