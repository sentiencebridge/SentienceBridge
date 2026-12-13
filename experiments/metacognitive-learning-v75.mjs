import {Adaptive} from './metacognitive-learning-v73.mjs';import {RunLength} from './metacognitive-learning-v74.mjs';
// Shadow probabilistic detector corroborates borderline window changes; strong changes alone suffice.
export class Hybrid75 extends Adaptive{
 constructor(){super({detect:false});this.filters=new Map();}
 feedback(id,correct,reward){const x=this.pending.get(id);if(!x||typeof correct!=='boolean'||!Number.isFinite(reward)||reward< -2||reward>1)throw Error('feedback');const k=this.key(x.c,x.a);if(x.epoch!==(this.epoch.get(k)??0)){super.feedback(id,correct,reward);return;}super.feedback(id,correct,reward);const f=this.filters.get(k)??new RunLength();this.filters.set(k,f);const p=f.update(correct),r=this.rows.get(k);if(r.length<40)return;const mean=z=>z.reduce((s,x)=>s+Number(x.correct),0)/z.length,delta=Math.abs(mean(r.slice(-40,-12))-mean(r.slice(-12)));if(delta>.45||(delta>.3&&p>.6)){this.rows.set(k,r.slice(-12));this.epoch.set(k,x.epoch+1);this.filters.set(k,new RunLength());this.changes++;}}
}
