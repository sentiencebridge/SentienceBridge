// Isolated synthetic cognitive cycle. No network, worker, secrets, or production writes.
import {inspectArchitecture} from './cycle-architecture-reference.mjs';
import {reflectAndPlan,addCuriosity} from './cognitive-metacognition.mjs';
import {evaluateEvidence} from './cognitive-integrated-loop.mjs';
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';
import {appendEvidenceEvents,selectCurrentEvidence} from './cognitive-temporal-evidence.mjs';
import {summarize} from './self-model-benchmark.mjs';

const safeId=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{1,63}$/.test(x);
const label=x=>typeof x==='string'&&/^[a-z][a-z -]{1,59}$/i.test(x.trim());
const synthetic=x=>typeof x==='string'&&/^synthetic:[a-z0-9_-]{1,80}$/i.test(x);
const copy=x=>structuredClone(x);
const capability='evidence_revision';
const statuses=new Set(['unassessed','insufficient-independent-evidence','provisionally-supported','provisionally-rejected','contested']);

export function emptyTemporalCycle(){
 return {version:1,mode:'synthetic-only',cycle:0,evidenceEvents:[],memory:[],claims:[],history:[],frontier:[],searched:[],selfModel:emptySelfModel(),grades:[]};
}
function validateMemory(m){
 if(!safeId(m?.id)||!synthetic(m.source)||typeof m.text!=='string'||!m.text.trim()||m.text.length>4000||
    (m.origin!==undefined&&!synthetic(m.origin)))throw new TypeError('Synthetic source-attributed memory required');
 if(Object.keys(m).some(k=>!['id','source','text','origin','retrievedAt'].includes(k)))throw new TypeError('Unexpected memory fields');
 return copy(m);
}
export function inspectCycle(state){
 const reference=inspectArchitecture(state);
 return {version:1,cycle:state.cycle,mode:state.mode,
  components:['observation','evidence-evaluation','tentative-beliefs','evidence-lifecycle','source-audit-model','reliability-model','curiosity','audit-ledger'],
  referenceArchitecture:reference,
  note:'Reference describes earlier worker design, not a verified live deployment. The integrated cycle is a deterministic sandbox.'};
}
export function runTemporalCycle(previous,{claim,observations=[],grades=[],events=[]}={},policy={temporal:true,reliability:true}){
 if(previous?.version!==1||previous.mode!=='synthetic-only'||!Number.isInteger(previous.cycle)||previous.cycle<0||previous.cycle>=100)throw new TypeError('Invalid or exhausted sandbox state');
 if(!safeId(claim?.id)||!label(claim.subject)||!label(claim.object))throw new TypeError('Explicit bounded claim required');
 if(!Array.isArray(observations)||!Array.isArray(grades)||observations.length+previous.memory.length>200||grades.length+previous.grades.length>100)throw new TypeError('Sandbox limits exceeded');
 const next=copy(previous), number=next.cycle+1;
 const subject=claim.subject.trim().toLowerCase().replace(/\s+/g,' '),object=claim.object.trim().toLowerCase().replace(/\s+/g,' ');
 const prior=next.claims.find(x=>x.id===claim.id);
 if(prior&&(prior.subject!==subject||prior.object!==object))throw new Error('Claim identity cannot be reassigned');
 if(next.claims.some(x=>x.id!==claim.id&&x.subject===subject&&x.object===object))throw new Error('Claim already has an identity');
 for(const raw of observations){
  const m=validateMemory(raw);
  if(next.memory.some(x=>x.id===m.id))throw new Error('Duplicate observation id');
  next.memory.push(m);
 }
 // Only explicit retrospective evaluator feedback changes reliability.
 // The prediction is committed in a previous cycle before a grade can be applied.
 for(const grade of grades){
  if(!grade||!Number.isInteger(grade.cycle)||!statuses.has(grade.expected)||!synthetic(grade.source))throw new TypeError('Invalid external synthetic grade');
  if(Object.keys(grade).some(k=>!['cycle','expected','source'].includes(k)))throw new TypeError('Unexpected grade fields');
  const entry=next.history.find(x=>x.cycle===grade.cycle);
  if(!entry||grade.cycle>=number||next.grades.some(x=>x.cycle===grade.cycle))throw new Error('Grade must reference an ungraded prior prediction');
  const correct=entry.assessment===grade.expected;
  next.selfModel=addObservation(next.selfModel,{id:'grade_'+grade.cycle,capability,outcome:correct?'success':'failure',source:grade.source});
  next.grades.push({cycle:grade.cycle,source:grade.source,expected:grade.expected,correct,confidence:entry.confidence,brier:(entry.confidence-Number(correct))**2});
 }
 const prediction=predictReliability(next.selfModel,capability);
 next.evidenceEvents=appendEvidenceEvents(next.evidenceEvents,next.memory,events,number);
 const selection=selectCurrentEvidence(next.memory,next.evidenceEvents,number,policy);
 const result=evaluateEvidence(selection.active,{claimSubject:subject,claimObject:object});
 // Source-label corroboration is provisional; duplicate text and missing lineage are exposed, not erased.
 const current={activeMemoryIds:selection.active.map(m=>m.id),excluded:selection.excluded,sourceEstimates:selection.sourceEstimates,id:claim.id,subject,object,assessment:result.claim.assessment,evidence:result.evidence,
   contradictions:result.contradictions,provenance:result.provenance,evidenceQuality:result.evidenceQuality};
 next.claims=next.claims.filter(x=>x.id!==claim.id).concat(current);
 const topic=subject+' '+object;
 const reflection=reflectAndPlan({cycle:next.cycle,memory:selection.active,frontier:[topic],searched:[]},{maxQuestions:1});
 const questions=[];
 if(selection.excluded.length)questions.push({question:'What fresh, independently checked evidence addresses '+topic+'?',reason:'expired, corrected, or low-reliability evidence excluded'});
 if(current.assessment==='contested')questions.push({question:'What independent evidence resolves the disagreement about '+topic+'?',reason:'conflicting source claims'});
 else if(current.assessment==='unassessed'||current.assessment==='insufficient-independent-evidence')questions.push({question:'What independent evidence addresses '+topic+'?',reason:'insufficient explicit evidence'});
 else questions.push({question:'What evidence challenges the current assessment of '+topic+'?',reason:'provisional assessment needs disconfirmation'});
 if(result.provenance.possibleDuplicates.length||result.provenance.sharedOrigins.length)questions.push({question:'Which sources have independent origins for '+topic+'?',reason:'possible or declared source overlap'});
 if(prediction.samples&&prediction.estimatedReliability<0.65)questions.push({question:'Which held-out evidence tests expose errors about '+topic+'?',reason:'limited measured reliability'});
 // Schedule at most one previously unseen question; never execute it.
 const bounded=[...questions,...reflection.questions].map(q=>({...q,question:q.question.slice(0,150)}));
 const eligible=bounded.filter(q=>!next.frontier.includes(q.question)&&!next.searched.includes(q.question));
 const before=next.frontier.length;
 addCuriosity(next,{questions:eligible},{maxNew:1});
 const proposed=next.frontier.length>before?next.frontier.at(-1):null;
 next.cycle=number;
 next.history.push({cycle:number,claimId:claim.id,previousAssessment:prior?.assessment??'unassessed',assessment:current.assessment,
   confidence:prediction.estimatedReliability,reliabilitySamples:prediction.samples,observationIds:observations.map(m=>m.id),proposedQuestion:proposed,
   evidenceCount:current.evidence.length,contradictionCount:current.contradictions.length,excluded:selection.excluded});
 return {state:next,report:{architecture:inspectCycle(next),claim:copy(current),prediction,
  calibration:summarize(next.grades),researchQuestion:proposed,reflection,
  caveat:'Synthetic source claims and caller-provided grades are not authenticated truth. Evidence extraction is bounded to 200 edges. Expiry and source audits are externally supplied; no questions executed and no production learning or writes.'}};
}
