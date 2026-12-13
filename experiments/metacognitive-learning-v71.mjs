// V71: bounded Bayesian evidence revision and cost-sensitive metacognitive learning.
// Synthetic binary hypotheses. Provenance and source accuracy are assumed or independently graded.
const prob=p=>Number.isFinite(p)&&p>0&&p<1;
const id=x=>typeof x==='string'&&/^[a-zA-Z0-9_-]{1,64}$/.test(x);
const logit=p=>Math.log(p/(1-p));
const logistic=x=>1/(1+Math.exp(-x));
export function entropy(p){if(!Number.isFinite(p)||p<0||p>1)throw Error('invalid probability');return p===0||p===1?0:-p*Math.log2(p)-(1-p)*Math.log2(1-p);}
export function posterior(p,report,accuracy){if(!prob(p)||typeof report!=='boolean'||!prob(accuracy))throw Error('invalid observation');return logistic(logit(p)+(report?1:-1)*logit(accuracy));}
export function revise(prior,records){
 if(!prob(prior)||!Array.isArray(records)||records.length>128)throw Error('invalid evidence set');
 const groups=new Map(),seen=new Set();
 for(const r of records){
  if(!r||!id(r.id)||!id(r.group)||typeof r.report!=='boolean'||!prob(r.accuracy)||seen.has(r.id))throw Error('invalid or repeated observation ID');
  seen.add(r.id);if(!groups.has(r.group))groups.set(r.group,[]);groups.get(r.group).push(r);
 }
 let odds=logit(prior),used=0,quarantined=0,support=0,oppose=0;
 for(const rows of groups.values()){
  const first=rows[0];
  if(rows.some(r=>r.report!==first.report||r.accuracy!==first.accuracy)){quarantined++;continue;}
  odds+=(first.report?1:-1)*logit(first.accuracy);used++;support+=Number(first.report);oppose+=Number(!first.report);
 }
 const p=logistic(odds);
 return Object.freeze({p,used,quarantined,conflicting:support>0&&oppose>0,authority:false});
}
export function informationGain(p,accuracy){
 if(!prob(p)||!prob(accuracy))throw Error('invalid design');
 const positive=p*accuracy+(1-p)*(1-accuracy);
 return Math.max(0,entropy(positive)-entropy(accuracy));
}
export function rankInvestigations(p,candidates,observedGroups=[]){
 if(!prob(p)||!Array.isArray(candidates)||candidates.length>16||!Array.isArray(observedGroups)||observedGroups.length>128||!observedGroups.every(id))throw Error('invalid menu');
 const seen=new Set();
 for(const c of candidates){if(!c||!id(c.id)||!id(c.group)||!prob(c.accuracy)||!Number.isFinite(c.cost)||c.cost<0||c.cost>1||seen.has(c.id))throw Error('invalid candidate');seen.add(c.id);}
 return candidates.filter(c=>!observedGroups.includes(c.group)).map(c=>({...c,informationBits:informationGain(p,c.accuracy),score:informationGain(p,c.accuracy)-c.cost,authority:false})).sort((a,b)=>b.score-a.score||a.id.localeCompare(b.id));
}
export class Learner {
 constructor({window=80,explore=.12,contexts=['agree','conflict']}={}){
  if(!Number.isSafeInteger(window)||window<8||window>1024||!Number.isFinite(explore)||explore<0||explore>1||!Array.isArray(contexts)||contexts.length<1||contexts.length>8||!contexts.every(id)||new Set(contexts).size!==contexts.length)throw Error('invalid learner');
  this.window=window;this.explore=explore;this.contexts=new Set(contexts);this.rows=new Map();this.pending=null;
 }
 check(c){if(!this.contexts.has(c))throw Error('unknown context');}
 sample(c,a){return this.rows.get(c+':'+a)??[];}
 estimate(c,a){const rows=this.sample(c,a);return {accuracy:(2+rows.filter(x=>x.correct).length)/(4+rows.length),utility:rows.length?rows.reduce((s,x)=>s+x.reward,0)/rows.length:0,n:rows.length};}
 choose(c,u){
  this.check(c);if(this.pending||!Number.isFinite(u)||u<0||u>=1)throw Error('invalid choice');
  const a=this.estimate(c,'cheap'),b=this.estimate(c,'deep');
  const arm=u<this.explore?u<this.explore/2?'cheap':'deep':!a.n?'cheap':!b.n?'deep':a.utility>=b.utility?'cheap':'deep';
  this.pending={c,arm};return arm;
 }
 record(c,arm,correct,reward){
  this.check(c);
  if(!this.pending||this.pending.c!==c||this.pending.arm!==arm||typeof correct!=='boolean'||!Number.isFinite(reward)||reward< -2||reward>1)throw Error('invalid completed feedback');
  const key=c+':'+arm;this.rows.set(key,[...this.sample(c,arm),{correct,reward}].slice(-this.window));this.pending=null;
 }
}
