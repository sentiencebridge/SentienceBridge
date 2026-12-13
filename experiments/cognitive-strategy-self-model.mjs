// Contextual strategy selection from completed externally graded synthetic episodes.
// No family, target, truth, payload, or evaluator metadata is used by the selector.
import {planningState} from './cognitive-research-planner.mjs';
export const POLICIES=['passive','fixed-priority','active','one-step','two-step','hybrid-one','hybrid-two'];
const validContext=x=>/^(gap|conflict|settled)\|(lifecycle|audit|reports|other)$/.test(x);
export function observableContext(descriptors,state,report){
 const s=planningState(state,report),claim=report.claim,active=new Set(claim.activeMemoryIds);
 const origins=new Set(s.votes.map(v=>v.origin));
 const relevant=descriptors.filter(d=>d.topic==='target');
 const phase=claim.assessment==='contested'?'conflict':claim.assessment.startsWith('provisionally-')?'settled':'gap';
 const affordance=relevant.some(d=>['revision','validity'].includes(d.kind)&&active.has(d.memoryId))?'lifecycle':
  relevant.some(d=>d.kind==='audit'&&origins.has(d.origin)&&!(s.audits[d.origin]?.samples>=3))?'audit':
  relevant.some(d=>d.kind==='report'&&!origins.has(d.origin)&&!s.audits[d.origin]?.excluded)?'reports':'other';
 return phase+'|'+affordance;
}
export function emptyStrategyModel(){return {version:1,frozen:false,observations:[],global:{},contexts:{}}}
function update(table,key,reward){
 const old=table[key]||{n:0,total:0};
 return {...table,[key]:{n:old.n+1,total:old.total+reward}};
}
export function observeStrategy(model,grade){
 if(model.version!==1||model.frozen)throw Error('Model must be trainable');
 if(!grade||Object.keys(grade).some(k=>!['id','context','policy','correct','falseCommitment','unsupportedCommitment','firstCorrect','budget','grader'].includes(k))||
 typeof grade.id!=='string'||!/^train_[a-z0-9_-]+$/.test(grade.id)||!validContext(grade.context)||!POLICIES.includes(grade.policy)||
 typeof grade.correct!=='boolean'||typeof grade.falseCommitment!=='boolean'||typeof grade.unsupportedCommitment!=='boolean'||
 !Number.isInteger(grade.budget)||grade.budget<1||grade.budget>16||
 (grade.firstCorrect!==null&&(!Number.isInteger(grade.firstCorrect)||grade.firstCorrect<0||grade.firstCorrect>grade.budget))||
 grade.grader!=='synthetic:external_fixture_grader')throw Error('Invalid training grade');
 if(model.observations.some(g=>g.id===grade.id))throw Error('Duplicate grade');
 // Predeclared scalar reward: exact final correctness, costly erroneous commitments,
 // modest credit for earlier correct assessments. Not subjective utility or truth.
 const reward=Number(grade.correct)-.75*Number(grade.falseCommitment)-.25*Number(grade.unsupportedCommitment)
  +.10*(grade.firstCorrect===null?0:(grade.budget-grade.firstCorrect)/grade.budget);
 return {version:1,frozen:false,observations:[...model.observations,{...grade,reward}],
 global:update(model.global,grade.policy,reward),contexts:{...model.contexts,[grade.context]:update(model.contexts[grade.context]||{},grade.policy,reward)}};
}
export function freezeStrategy(model){return {...structuredClone(model),frozen:true}}
export function chooseStrategy(model,context,{globalOnly=false}={}){
 if(!model.frozen||!validContext(context))throw Error('Frozen model and observable context required');
 const estimates=POLICIES.map(policy=>{
  const g=model.global[policy]||{n:0,total:0},c=model.contexts[context]?.[policy]||{n:0,total:0};
  const global=(g.total+2*.5)/(g.n+2);
  // Four pseudo-observations from global experience regularize sparse contexts.
  const local=globalOnly?global:(c.total+4*global)/(c.n+4);
  return {policy,estimate:local,global,contextSamples:c.n,globalSamples:g.n};
 });
 estimates.sort((a,b)=>b.estimate-a.estimate||POLICIES.indexOf(a.policy)-POLICIES.indexOf(b.policy));
 return {policy:estimates[0].policy,context,estimates,globalOnly};
}
