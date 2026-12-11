// Isolated, bounded, deterministic cognitive cycle. Synthetic inputs only.
import {evaluateEvidence} from '../cognitive-integrated-loop.mjs';
import {emptySelfModel,addObservation,predictReliability} from '../cognitive-self-model.mjs';
import {inspectArchitecture} from './cognitive-architecture.mjs';
import {reflectAndPlan,addCuriosity} from './cognitive-metacognition.mjs';
import {recall} from './cognitive-memory-recall.mjs';
const id=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{1,63}$/.test(x);
const synthetic=x=>typeof x==='string'&&x.startsWith('synthetic:')&&x.length<=200;
const label=x=>typeof x==='string'&&/^[a-z][a-z -]{1,60}$/i.test(x);
const labels=new Set(['unassessed','insufficient-independent-evidence','contested','provisionally-supported','provisionally-rejected']);
export function initialState(){
 return {version:1,cycle:0,memory:[],claims:{},selfModel:emptySelfModel(),history:[],frontier:[],searched:[]};
}
export function cognitiveCycle(previous,{observations=[],claims=[],grades=[]}={}){
 const state=structuredClone(previous);
 if(state.version!==1||!Number.isInteger(state.cycle)||state.cycle<0||state.cycle>=100)throw Error('Invalid or exhausted experiment');
 if(!Array.isArray(observations)||!Array.isArray(claims)||!Array.isArray(grades)||observations.length>20||claims.length>10||grades.length>20)throw Error('Cycle bounds exceeded');
 if(state.memory.length+observations.length>200)throw Error('Memory bound exceeded; no silent eviction');
 for(const o of observations){
  if(!id(o.id)||!synthetic(o.source)||!synthetic(o.origin)||typeof o.text!=='string'||!o.text.trim()||o.text.length>300||state.memory.some(x=>x.id===o.id))throw Error('Invalid or duplicate synthetic observation');
  // Preserve only explicit allowed fields. No credentials, metadata or external access.
  state.memory.push({id:o.id,text:o.text,source:o.source,origin:o.origin});
 }
 for(const c of claims){
  if(!id(c.id)||c.id.length>40||!label(c.subject)||!label(c.object)||Object.hasOwn(state.claims,c.id))throw Error('Invalid or repeated claim');
  const subject=c.subject.toLowerCase(),object=c.object.toLowerCase();
  if(Object.values(state.claims).some(x=>x.subject===subject&&x.object===object))throw Error('Duplicate claim pair');
  state.claims[c.id]={id:c.id,subject,object,assessment:'unassessed'};
 }
 if(Object.keys(state.claims).length>20)throw Error('Claim bound exceeded');
 // Only feedback about a recorded prior prediction may update reliability.
 // The caller supplies the expected label as an independent synthetic grader.
 for(const g of grades){
  if(!synthetic(g.source)||!labels.has(g.expected)||!Number.isInteger(g.cycle)||g.cycle<1||g.cycle>previous.cycle||!id(g.claimId))throw Error('Invalid external grade');
  const past=previous.history.find(h=>h.cycle===g.cycle)?.predictions.find(p=>p.id===g.claimId);
  if(!past)throw Error('No prior prediction to grade');
  const gradeKey='grade_'+g.cycle+'_'+g.claimId;
  if(state.selfModel.observations.some(o=>o.id===gradeKey))throw Error('Prediction already graded');
  state.selfModel=addObservation(state.selfModel,{id:gradeKey,capability:'evidence_revision',outcome:past.assessment===g.expected?'success':'failure',source:g.source});
 }
 const predictions=[];
 for(const c of Object.values(state.claims)){
  const result=evaluateEvidence(state.memory,{claimSubject:c.subject,claimObject:c.object});
  const before=c.assessment;
  c.assessment=result.claim.assessment;
  predictions.push({id:c.id,subject:c.subject,object:c.object,previous:before,assessment:c.assessment,evidence:result.evidence,contradictions:result.contradictions,provenance:result.provenance,evidenceQuality:result.evidenceQuality,retrieval:recall(state,c.subject+' '+c.object,{limit:3}).map(r=>({index:r.index,source:r.source,score:r.score})),reliability:predictReliability(state.selfModel,'evidence_revision')});
 }
 // Prioritize contested beliefs, then insufficient evidence. No task execution.
 const gaps=predictions.filter(p=>['contested','unassessed','insufficient-independent-evidence'].includes(p.assessment)).sort((a,b)=>Number(b.assessment==='contested')-Number(a.assessment==='contested'));
 const prioritized=gaps.map(p=>p.subject+' and '+p.object);
 const planning={...state,frontier:[...new Set(prioritized)]};
 const reflection=prioritized.length?reflectAndPlan(planning,{maxQuestions:1}):{questions:[],assessment:'no_current_evidence_gap'};
 const questions=reflection.questions.filter(q=>q.question.length<=150&&!state.frontier.includes(q.question)&&!state.searched.includes(q.question));
 addCuriosity(state,{questions},{maxNew:1});
 state.cycle++;
 const architecture={reference:inspectArchitecture({cycle:state.cycle}),activeComponents:['synthetic-memory','keyword-recall','explicit-evidence-evaluation','belief-revision','graded-reliability','bounded-curiosity'],inactiveComponents:['live-worker','network-research','production-memory','Genesis'],note:'Reference map describes PR7, not deployed components.'};
 const record={cycle:state.cycle,predictions,reflection:{...reflection,questions:questions.slice(0,1)},architecture};
 state.history.push(record);
 return {state,record:structuredClone(record)};
}
