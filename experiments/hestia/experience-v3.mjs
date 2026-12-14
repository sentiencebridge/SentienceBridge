// V3: bounded temporal retrieval and evidence-grounded comparison. No writes.
import {buildExperienceIndex} from './experience-v2.mjs';
const clone=x=>structuredClone(x);
const actions=new Set(['read','observe','experiment','create','move','rest','return','leave']);
export function temporalRecall(catalog,world,journal,query){
 if(!query||typeof query!=='object'||Array.isArray(query))throw Error('query');
 const {room,actionType,conceptId,asOf=128,limit=4}=query;
 if(Object.keys(query).some(k=>!['room','actionType','conceptId','asOf','limit'].includes(k)))throw Error('query-key');
 if(!Number.isInteger(asOf)||asOf<0||asOf>128||!Number.isInteger(limit)||limit<1||limit>16)throw Error('bounds');
 if(room!==undefined&&!world.rooms.some(r=>r.id===room))throw Error('room');
 if(actionType!==undefined&&!actions.has(actionType))throw Error('action');
 if(conceptId!==undefined&&!catalog.some(c=>c.id===conceptId))throw Error('concept');
 const rows=buildExperienceIndex(catalog,world,journal).filter(r=>r.sequence<=asOf&&(room===undefined||r.room===room)&&(actionType===undefined||r.actionType===actionType)&&(conceptId===undefined||r.observation.concept?.id===conceptId));
 return {schema:'hestia-temporal-v3',asOf,total:rows.length,matches:clone(rows.slice(-limit).reverse()),authority:false,ingestion:false};
}
export function compareTrials(catalog,world,journal,asOf=128){
 const r=temporalRecall(catalog,world,journal,{room:'lab',actionType:'experiment',asOf,limit:2});
 if(r.matches.length!==2)return {status:'insufficient-evidence',evidence:[],authority:false,ingestion:false};
 const [recent,prior]=r.matches;
 const delta=recent.observation.after.map((v,i)=>v-prior.observation.after[i]);
 return {status:'review-required',evidence:[prior.eventId,recent.eventId],delta,claimClass:'simulated-trial-comparison',authority:false,ingestion:false};
}
