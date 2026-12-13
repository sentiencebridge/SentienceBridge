import {Discount76} from './metacognitive-learning-v76.mjs';
// Adapt discount by comparing prequential Bernoulli losses on observed feedback.
export class Discount77 extends Discount76{
 constructor(){super();this.loss=new Map();}
 stats(c,a){const k=this.key(c,a),rows=this.rows.get(k)??[],loss=this.loss.get(k)??[0,0,0];const rates=[.97,.985,.995],j=loss.indexOf(Math.min(...loss));let n=0,yes=0,reward=0;for(const x of rows){const w=rates[j]**Math.max(0,this.clock-x.id);n+=w;yes+=w*Number(x.correct);reward+=w*x.reward;}return {p:(2+yes)/(4+n),n,reward:n?reward/n:0};}
 feedback(id,correct,reward){const x=this.pending.get(id);if(!x||typeof correct!=='boolean'||!Number.isFinite(reward)||reward< -2||reward>1)throw Error('feedback');const k=this.key(x.c,x.a),rows=this.rows.get(k)??[],prev=this.loss.get(k)??[0,0,0];const scores=[.97,.985,.995].map((d,i)=>{let n=0,y=0;for(const r of rows){const w=d**Math.max(0,this.clock-r.id);n+=w;y+=w*Number(r.correct);}return .97*prev[i]+((2+y)/(4+n)-Number(correct))**2;});this.loss.set(k,scores);super.feedback(id,correct,reward);}
}
