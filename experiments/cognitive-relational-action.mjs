// Relational lead representations: observable provenance and menu complementarity.
// No unrevealed report content, gold labels, episode names or source-name semantics.
import {planningState} from './cognitive-research-planner.mjs';
import {actionFeatures} from './cognitive-action-value.mjs';
import {utility} from './cognitive-switch-value.mjs';
const bucket=n=>n===0?'0':n===1?'1':'2+';
export function relationalFeatures(descriptors,state,report,left,stagnation=0){
 const f=actionFeatures(descriptors,state,report,left,stagnation),s=planningState(state,report);
 const votes=new Map();for(const v of s.votes){if(!votes.has(v.origin))votes.set(v.origin,new Set());votes.get(v.origin).add(v.sign)}
 const active=new Set(report.claim.activeMemoryIds),mem=new Map(state.memory.filter(m=>active.has(m.id)).map(m=>[m.id,m]));
 const counts=[...votes.values()].reduce((a,v)=>{if(v.size===1)a[v.has(1)?0:1]++;return a},[0,0]);
 const role=o=>{
  const v=votes.get(o);if(!v)return 'no-vote';if(v.size!==1)return 'self-conflict';
  const i=v.has(1)?0:1;return counts[i]===counts[1-i]?'balanced':counts[i]>counts[1-i]?'majority':'minority';
 };
 const related=(d,kind,o)=>descriptors.some(x=>x.id!==d.id&&x.topic==='target'&&x.kind===kind&&x.origin===o);
 const classes=f.classes.map(c=>{
  const d=descriptors.find(x=>x.id===c.id),o=d.origin??mem.get(d.memoryId)?.origin??mem.get(d.memoryId)?.source;
  let detail=c.type;
  if(d.topic==='target'&&d.kind==='audit')detail+=':'+role(o)+':'+(related(d,'report',o)?'report-linked':'no-report')+':'+bucket(s.audits[o]?.samples||0);
  if(d.topic==='target'&&d.kind==='report')detail+=':'+(related(d,'audit',o)?'audit-linked':'no-audit')+':'+role(o);
  if(d.topic==='target'&&['revision','validity'].includes(d.kind)){
   const asserted=s.votes.some(v=>v.id===d.memoryId);
   detail+=':'+role(o)+':'+(asserted?'asserted':'other-record')+':'+(o&&related(d,'audit',o)?'audit-linked':'no-audit');
  }
  // An unseen audit can be useful only if a source report remains accessible.
  const eligible=d.topic==='target'&&c.type!=='audit-complete'&&!(c.type==='audit-unseen'&&!related(d,'report',o))
    &&!['revision-inactive','validity-inactive','report-excluded'].includes(c.type);
  return {...c,detail,eligible};
 });
 return {...f,classes};
}
const keys=(f,b,a)=>[
 b.type+'>'+a.type,
 f.left+'|'+b.type+'>'+a.type,
 f.phase+'|'+f.left+'|'+b.type+'>'+a.type,
 f.phase+'|'+f.left+'|'+b.detail+'>'+a.detail,
 [f.phase,f.shape,f.left,f.stagnation,b.detail+'>'+a.detail].join('|')
];
export const emptyRelational=()=>({version:1,frozen:false,tables:Array.from({length:5},()=>({})),grades:[]});
export function observeRelational(model,g){
 if(model.frozen||model.version!==1)throw Error('Model must be trainable');
 const b=g.features?.classes.find(c=>c.id===g.baseId),a=g.features?.classes.find(c=>c.id===g.altId);
 if(!b||!a||b.id===a.id||!g.id.startsWith('train_')||g.grader!=='synthetic:external_fixture_grader'||![g.base,g.alternative].every(o=>o&&['correct','falseCommitment','unsupportedCommitment'].every(k=>typeof o[k]==='boolean')))throw Error('Invalid paired grade');
 const delta=utility(g.alternative)-utility(g.base);
 for(const [i,k] of keys(g.features,b,a).entries()){
  const p=model.tables[i][k]||{n:0,sum:0};model.tables[i][k]={n:p.n+1,sum:p.sum+delta};
 }
 model.grades.push({id:g.id,base:b.detail,alternative:a.detail,phase:g.features.phase,left:g.features.left,delta});
 return model;
}
export const freezeRelational=m=>({...structuredClone(m),frozen:true});
export function chooseRelational(model,f,baseId,used,{mode='relational',cost=.08}={}){
 if(!model.frozen||!['relational','coarse-gated'].includes(mode)||!Number.isInteger(used)||used<0)throw Error('Invalid frozen decision');
 const b=f.classes.find(x=>x.id===baseId);if(!b)throw Error('Unknown baseline');
 const estimates=f.classes.filter(x=>x.id!==baseId).map(a=>{
  let value=0;const samples=[];
  for(const [i,k] of keys(f,b,a).entries()){
   if(mode==='coarse-gated'&&i>=3)break;
   const t=model.tables[i][k]||{n:0,sum:0};samples.push(t.n);
   value=(t.sum+8*value)/(t.n+8);
  }
  const same=mode==='coarse-gated'?a.type===b.type:a.detail===b.detail;
  // For finer distinctions require local relational observations, not only broad priors.
  const support=mode==='coarse-gated'?samples[2]:Math.max(samples[3],samples[4]);
  if(same)value=0;
  return {id:a.id,type:a.type,detail:a.detail,eligible:a.eligible,samples,support,estimatedGain:value,netGain:value-cost};
 }).sort((a,b)=>b.netGain-a.netGain);
 const best=estimates.find(x=>x.eligible&&x.support>=8&&x.netGain>.04);
 const changed=used===0&&!!best;
 return {id:changed?best.id:baseId,baseId,changed,features:f,estimates,reason:used?'intervention-limit':changed?'supported-relational-value':'retain-active-action'};
}
