// Action-level intervention value learned from completed paired sandbox rollouts.
import {planningState} from './cognitive-research-planner.mjs';
import {observableContext} from './cognitive-strategy-self-model.mjs';
import {utility} from './cognitive-switch-value.mjs';
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
export function actionFeatures(descriptors,state,report,left,stagnation=0){
 const s=planningState(state,report),active=new Set(report.claim.activeMemoryIds),origins=new Set(s.votes.map(v=>v.origin));
 const phase=observableContext(descriptors,state,report).split('|')[0];
 const signed=new Set(s.votes.map(v=>v.sign));
 const shape=origins.size===0?'none':signed.size>1?'mixed':origins.size===1?'single':'multiple';
 const classes=descriptors.map(d=>{
  const audit=s.audits[d.origin];let type='other';
  if(d.topic!=='target')type='irrelevant';
  else if(d.kind==='report')type=audit?.excluded?'report-excluded':origins.has(d.origin)?'report-repeat':'report-new';
  else if(d.kind==='audit')type=audit?.samples>=3?'audit-complete':origins.has(d.origin)?audit?.samples?'audit-partial':'audit-current':'audit-unseen';
  else if(['revision','validity'].includes(d.kind))type=d.kind+(active.has(d.memoryId)?'-current':'-inactive');
  return {id:d.id,type};
 });
 return {phase,shape,left,stagnation:Math.min(2,stagnation),classes};
}
const keys=(f,base,alt)=>[base+'>'+alt, f.left+'|'+base+'>'+alt,f.phase+'|'+f.left+'|'+base+'>'+alt,
 [f.phase,f.shape,f.left,f.stagnation,base+'>'+alt].join('|')];
export function emptyActionModel(){return {version:1,frozen:false,grades:[],tables:[{},{},{},{}]}}
export function recordActionGrade(model,g){
 if(model.frozen||model.version!==1)throw Error('Model must be trainable');
 if(!g||typeof g.id!=='string'||!g.id.startsWith('train_')||!g.features||!Number.isInteger(g.features.left)||g.features.left<1||g.features.left>4||
 !g.features.classes.some(x=>x.id===g.baseId)||!g.features.classes.some(x=>x.id===g.altId)||g.baseId===g.altId||
 g.grader!=='synthetic:external_fixture_grader'||![g.base,g.alternative].every(o=>o&&['correct','falseCommitment','unsupportedCommitment'].every(k=>typeof o[k]==='boolean')))throw Error('Invalid paired action grade');
 const base=g.features.classes.find(x=>x.id===g.baseId).type,alt=g.features.classes.find(x=>x.id===g.altId).type;
 const delta=utility(g.alternative)-utility(g.base);
 // The action identities are logged for audit; estimates only use feature classes.
 for(const [i,k] of keys(g.features,base,alt).entries()){
  const p=model.tables[i][k]||{n:0,sum:0};model.tables[i][k]={n:p.n+1,sum:p.sum+delta};
 }
 model.grades.push({...structuredClone(g),delta});return model;
}
export const freezeAction=m=>({...structuredClone(m),frozen:true});
export function chooseAction(model,features,baseId,used,{mode='contextual',cost=.08}={}){
 if(!model.frozen||!['contextual','pooled'].includes(mode)||!Number.isInteger(used)||used<0)throw Error('Invalid frozen selection');
 const base=features.classes.find(x=>x.id===baseId);if(!base)throw Error('Unknown baseline action');
 const estimates=features.classes.filter(x=>x.id!==baseId).map(a=>{
  const ks=keys(features,base.type,a.type);let value=0,n=0;const samples=[];
  for(let i=0;i<(mode==='pooled'?1:4);i++){
   const t=model.tables[i][ks[i]]||{n:0,sum:0};samples.push(t.n);
   value=(t.sum+8*value)/(t.n+8);n=Math.max(n,t.n);
  }
  // No claim of distinction between two leads with identical observable classes.
  if(a.type===base.type)value=0;
  return {id:a.id,type:a.type,estimatedGain:value,samples,maxSamples:n,netGain:value-cost};
 }).sort((a,b)=>b.netGain-a.netGain);
 const best=estimates.find(x=>x.maxSamples>=8&&x.netGain>.04);
 const changed=used===0&&!!best;
 return {id:changed?best.id:baseId,baseId,changed,features,estimates,reason:used?'intervention-limit':changed?'positive-learned-action-value':'retain-active-action'};
}
