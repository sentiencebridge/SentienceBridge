import {Budget78,value} from './metacognitive-learning-v78.mjs';
// Explore under uncertainty: use a bounded upper reliability estimate and a minimum exploration floor.
export class Budget79 extends Budget78{
 choose(id,c,p,u,cost){if(!Number.isInteger(id)||id<this.clock||this.pending.has(id)||this.pending.size>=128||!['agree','conflict'].includes(c)||!(p>0&&p<1)||!(u>=0&&u<1)||!['cheap','deep'].every(a=>Number.isFinite(cost[a])&&cost[a]>=0))throw Error('choice');this.clock=id;const arms=['cheap','deep'],s=arms.map(a=>this.stats(c,a)),scores=s.map((x,i)=>value(p,Math.min(.98,x.p+.7*Math.sqrt(x.p*(1-x.p)/(4+x.n))))-cost[arms[i]]);let a=arms[Number(scores[1]>scores[0])];if(u<.16)a=arms[Number(u>=.08)];else if(Math.max(...scores)<=0)return 'stop';this.pending.set(id,{c,a});return a;}
}
