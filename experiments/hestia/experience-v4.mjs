// V4: read-only structured episodic observations. Never generalize simulated evidence into real facts.
import {temporalRecall} from './experience-v3.mjs';
export function recallTrialSequence(catalog,world,journal,asOf=128,limit=8){
 const r=temporalRecall(catalog,world,journal,{room:'lab',actionType:'experiment',asOf,limit});
 return {schema:'hestia-trials-v4',events:r.matches.reverse().map(m=>({sequence:m.sequence,evidenceId:m.eventId,growth:[...m.observation.after],scope:'toy-simulation'})),authority:false,ingestion:false};
}
export function recallConcept(catalog,world,journal,conceptId,asOf=128){
 const r=temporalRecall(catalog,world,journal,{room:'library',actionType:'read',conceptId,asOf,limit:1});
 if(!r.matches.length)return {status:'insufficient-evidence',authority:false,ingestion:false};
 const e=r.matches[0];return {status:'review-required',evidenceId:e.eventId,conceptId,claimClass:e.observation.claimClass,source:e.observation.concept.source,text:e.observation.concept.text,authority:false,ingestion:false};
}
export function comparePlantHistory(catalog,world,journal,{asOf=128,plant,earlier,later}={}){
 if(![0,1].includes(plant)||!Number.isInteger(earlier)||!Number.isInteger(later)||earlier>=later||earlier<1||later>asOf)throw Error('comparison bounds');
 const r=recallTrialSequence(catalog,world,journal,asOf,16);
 const a=r.events.find(e=>e.sequence===earlier),b=r.events.find(e=>e.sequence===later);
 if(!a||!b)return {status:'insufficient-evidence',authority:false,ingestion:false};
 const diff=b.growth[plant]-a.growth[plant];return {status:'review-required',relation:diff>0?'increase':diff<0?'decrease':'equal',difference:diff,evidence:[a.evidenceId,b.evidenceId],scope:'toy-simulation',authority:false,ingestion:false};
}
