import {Discount77} from './metacognitive-learning-v77.mjs';import {posterior} from './metacognitive-learning-v71.mjs';
// Expected Brier improvement minus investigation cost, in the same utility units.
export function value(p,a){const r=p*a+(1-p)*(1-a);const q1=posterior(p,true,a),q0=posterior(p,false,a);return p*(1-p)-(r*q1*(1-q1)+(1-r)*q0*(1-q0));}
export class Budget78 extends Discount77{
 choose(id,c,p,u,cost){if(!Number.isInteger(id)||id<this.clock||this.pending.has(id)||this.pending.size>=128||!['agree','conflict'].includes(c)||!(p>0&&p<1)||!(u>=0&&u<1)||!['cheap','deep'].every(a=>Number.isFinite(cost[a])&&cost[a]>=0))throw Error('choice');this.clock=id;const arms=['cheap','deep'],scores=arms.map(a=>value(p,this.stats(c,a).p)-cost[a]);let a=arms[Number(scores[1]>scores[0])];if(u<.12)a=arms[Number(u>=.06)];else if(Math.max(...scores)<=0)return 'stop';this.pending.set(id,{c,a});return a;}
}
