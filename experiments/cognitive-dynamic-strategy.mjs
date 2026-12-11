// Dynamic metacognitive strategy selector: budget-conditioned estimates of
// suffix return from completed training trajectories; no live grading.
import {POLICIES,observableContext,chooseStrategy} from './cognitive-strategy-self-model.mjs';
const key=(context,remaining)=>context+'|'+remaining;
const contextValid=c=>/^(gap|conflict|settled)\|(lifecycle|audit|reports|other)$/.test(c);
export function emptyDynamicModel(){return {version:1,frozen:false,grades:[],contexts:{},budgets:{}}}
const add=(table,k,policy,reward)=>{
 const t=table[k]||{},p=t[policy]||{n:0,total:0};
 return {...table,[k]:{...t,[policy]:{n:p.n+1,total:p.total+reward}}};
};
export function addCompletedTrajectory(model,grade){
 if(model.version!==1||model.frozen)throw Error('Dynamic model must be trainable');
 if(!grade||Object.keys(grade).some(k=>!['id','policy','contexts','correct','falseCommitment','unsupportedCommitment','grader'].includes(k))||
 typeof grade.id!=='string'||!/^train_[a-z0-9_-]+$/.test(grade.id)||!POLICIES.includes(grade.policy)||
 !Array.isArray(grade.contexts)||grade.contexts.length!==4||!grade.contexts.every(contextValid)||
 typeof grade.correct!=='boolean'||typeof grade.falseCommitment!=='boolean'||typeof grade.unsupportedCommitment!=='boolean'||
 grade.grader!=='synthetic:external_fixture_grader')throw Error('Invalid completed trajectory grade');
 if(model.grades.some(g=>g.id===grade.id))throw Error('Duplicate grade');
 const reward=Number(grade.correct)-.75*Number(grade.falseCommitment)-.25*Number(grade.unsupportedCommitment);
 let contexts=model.contexts,budgets=model.budgets;
 for(let i=0;i<grade.contexts.length;i++){
  const remaining=4-i;
  contexts=add(contexts,key(grade.contexts[i],remaining),grade.policy,reward);
  budgets=add(budgets,String(remaining),grade.policy,reward);
 }
 return {version:1,frozen:false,grades:[...model.grades,{...structuredClone(grade),reward}],contexts,budgets};
}
export function freezeDynamic(model){return {...structuredClone(model),frozen:true}}
export function chooseDynamic(model,staticModel,context,remaining,previous=null,{switchMargin=.04,contextual=true}={}){
 if(!model.frozen||!staticModel.frozen||!contextValid(context)||!Number.isInteger(remaining)||remaining<1||remaining>4||
 (previous!==null&&!POLICIES.includes(previous))||!Number.isFinite(switchMargin)||switchMargin<0)throw Error('Invalid frozen decision input');
 const initial=chooseStrategy(staticModel,context);
 const prior=new Map(initial.estimates.map(e=>[e.policy,e.estimate]));
 const estimates=POLICIES.map(policy=>{
  const b=model.budgets[String(remaining)]?.[policy]||{n:0,total:0};
  const c=model.contexts[key(context,remaining)]?.[policy]||{n:0,total:0};
  const global=(b.total+4*prior.get(policy))/(b.n+4);
  const estimate=contextual?(c.total+8*global)/(c.n+8):global;
  return {policy,estimate,samples:c.n,budgetSamples:b.n};
 }).sort((a,b)=>b.estimate-a.estimate||POLICIES.indexOf(a.policy)-POLICIES.indexOf(b.policy));
 // Start from the previously validated static selector. Only change later
 // if a measured alternative clears the predeclared switching margin.
 const incumbent=previous??initial.policy;
 const current=estimates.find(e=>e.policy===incumbent),best=estimates[0];
 const switchAllowed=previous!==null&&best.policy!==incumbent&&best.samples>=4&&best.estimate-current.estimate>switchMargin;
 return {policy:switchAllowed?best.policy:incumbent,context,remaining,previous,switched:switchAllowed,estimates,
 reason:previous===null?'initial-static-selection':switchAllowed?'estimated-return-improvement':'retain-incumbent'};
}
export {observableContext};
