import {planExperiments} from './experiment-planning-v111.mjs';
// Two-stage decision tree, known conditionally independent likelihoods, review only.
export function planTwo(prior,experiments,budget=2){
 if(!Number.isFinite(budget)||budget<=0||!Array.isArray(experiments)||experiments.length>32)throw Error('bounds');
 const first=planExperiments(prior,experiments,{budget}).ranked;
 const results=first.map(f=>{const e=experiments.find(x=>x.id===f.id),p=prior.reduce((a,v,i)=>a+v*e.likelihood[i],0);
 const branch=(positive,prob)=>{if(prob<=0||budget-e.cost<=0)return null;const post=prior.map((v,i)=>v*(positive?e.likelihood[i]:1-e.likelihood[i])/prob);return planExperiments(post,experiments.filter(x=>x.id!==e.id),{budget:budget-e.cost}).ranked.sort((a,b)=>b.gain-a.gain||a.id.localeCompare(b.id))[0]??null;};
 const yes=branch(true,p),no=branch(false,1-p);
 return {id:f.id,expectedGain:f.gain+p*(yes?.gain??0)+(1-p)*(no?.gain??0),yes:yes?.id??null,no:no?.id??null};});
 results.sort((a,b)=>b.expectedGain-a.expectedGain||a.id.localeCompare(b.id));return {recommendation:results[0]?.expectedGain>1e-9?results[0]:null,authority:false};
}