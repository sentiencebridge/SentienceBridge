// Hestia V2: deterministic, read-only episodic retrieval and provenance.
// Node research adapter only; no network, private data, writes or authority.
import {createHash} from 'node:crypto';
import {restoreHestia,memoryCandidates,MAX_EVENTS} from './runtime.mjs';
const hash=x=>createHash('sha256').update(JSON.stringify(x)).digest('hex');
const clone=x=>structuredClone(x);
const kinds=new Set(['read','observe','experiment','create','move','rest','return','leave']);
export function buildExperienceIndex(catalog,world,journal){
 const verified=restoreHestia(catalog,world,journal).exportJournal();
 const candidates=memoryCandidates(catalog,world,verified);
 const context=hash({catalog,world});let prefix=context;
 return Object.freeze(candidates.map((c,i)=>{
  const event=verified.events[i];prefix=hash({prefix,event});
  return Object.freeze({...clone(c),eventId:'hestia-v2:'+prefix,contextDigest:context,sequence:event.sequence,room:event.room,actionType:event.action.type,recordClass:'simulation-observation',requiresReview:true,authority:false});
 }));
}
export function retrieveExperiences(catalog,world,journal,query={}){
 if(!query||typeof query!=='object'||Array.isArray(query))throw Error('query');
 const {room,actionType,conceptId,limit=5}=query;
 if(Object.keys(query).some(k=>!['room','actionType','conceptId','limit'].includes(k)))throw Error('query-key');
 if(!Number.isInteger(limit)||limit<1||limit>16)throw Error('limit');
 if(room!==undefined&&!world.rooms.some(r=>r.id===room))throw Error('room');
 if(actionType!==undefined&&!kinds.has(actionType))throw Error('action');
 if(conceptId!==undefined&&!catalog.some(c=>c.id===conceptId))throw Error('concept');
 const rows=buildExperienceIndex(catalog,world,journal).filter(r=>(room===undefined||r.room===room)&&(actionType===undefined||r.actionType===actionType)&&(conceptId===undefined||r.observation.concept?.id===conceptId));
 return {schema:'hestia-retrieval-v2',matches:clone(rows.slice(-limit).reverse()),total:rows.length,maxJournal:MAX_EVENTS,authority:false,ingestion:false,subjectiveExperience:'not-established'};
}
// A reflection is a bounded evidence reference, never a factual assertion.
export function reflectionCandidate(catalog,world,journal,query){
 const r=retrieveExperiences(catalog,world,journal,query);
 return {schema:'hestia-reflection-v2',kind:'review-only-reflection-input',evidence:r.matches.map(m=>m.eventId),status:r.matches.length?'review-required':'insufficient-evidence',authority:false,ingestion:false};
}
