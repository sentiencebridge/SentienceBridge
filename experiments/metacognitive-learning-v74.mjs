import {Adaptive} from './metacognitive-learning-v73.mjs';
import {Hybrid} from './metacognitive-learning-v72.mjs';
// Bounded Bayesian run-length filter for Bernoulli reliability observations.
// Change probability is posterior mass on runs <= 8, not constant-hazard r=0.
export class RunLength{
 constructor(hazard=.02,max=96){if(!(hazard>0&&hazard<1)||!Number.isInteger(max)||max<16||max>256)throw Error('bounds');this.h=hazard;this.max=max;this.r=[{p:1,a:1,b:1}];}
 update(y){if(typeof y!=='boolean')throw Error('label');const next=[{p:0,a:1+Number(y),b:2-Number(y)}];for(let i=0;i<this.r.length;i++){const {p,a,b}=this.r[i],pred=y?a/(a+b):b/(a+b);next[0].p+=p*this.h*.5;if(i+1<this.max)next.push({p:p*(1-this.h)*pred,a:a+Number(y),b:b+Number(!y)});}const norm=next.reduce((s,x)=>s+x.p,0);this.r=next.map(x=>({...x,p:x.p/norm}));return this.r.slice(0,8).reduce((s,x)=>s+x.p,0);}
}
export class Bayesian extends Adaptive{
 constructor(){super({detect:false});this.filters=new Map();}
 feedback(id,correct,reward){const x=this.pending.get(id);if(!x||typeof correct!=='boolean'||!Number.isFinite(reward)||reward< -2||reward>1)throw Error('feedback');const k=this.key(x.c,x.a);if(x.epoch!==(this.epoch.get(k)??0)){super.feedback(id,correct,reward);return;}super.feedback(id,correct,reward);const f=this.filters.get(k)??new RunLength();this.filters.set(k,f);const prob=f.update(correct),rows=this.rows.get(k);if(rows.length>=32&&prob>.8){this.rows.set(k,rows.slice(-8));this.epoch.set(k,x.epoch+1);this.filters.set(k,new RunLength());this.changes++;}}
}
