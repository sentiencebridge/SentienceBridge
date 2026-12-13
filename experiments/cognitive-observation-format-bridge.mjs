// Experimental format bridge, not a Cognitive Lab capability benchmark.
// The adapter performs event recency and reprint filtering itself; the existing
// evidence engine only aggregates the resulting source-attributed claims.
import {evaluateEvidence} from './cognitive-integrated-loop.mjs';

export function adaptObservationCase(c) {
 if(!c||typeof c.id!=='string'||typeof c.query!=='string'||!Array.isArray(c.events)) throw new TypeError('Invalid observation case');
 if(c.events.length>200) throw new TypeError('Too many events');
 const query=c.query.trim().toLowerCase();
 if(!query||query.length>80||!/^[a-z ]+$/.test(query)) throw new TypeError('Invalid query');
 const latest=new Map();
 const ids=new Set();
 for(const e of c.events){
  if(!e||typeof e.id!=='string'||ids.has(e.id)||typeof e.origin!=='string'||!e.origin.trim()||typeof e.claim!=='string'||!['observation','reprint'].includes(e.kind)||!['supports','opposes'].includes(e.stance)) throw new TypeError('Invalid event');
  ids.add(e.id);
  if(e.kind==='observation'&&e.claim.trim().toLowerCase()===query) latest.set(e.origin,e);
 }
 const subject='observations', object=query;
 const memories=[...latest.values()].map(e=>({
  source:e.origin,origin:e.origin,
  text:`Observations ${e.stance==='supports'?'supports':'contradicts'} ${query}.`
 }));
 return {id:c.id,subject,object,memories,activeSupportingIds:[...latest.values()].filter(e=>e.stance==='supports').map(e=>e.id),activeOpposingIds:[...latest.values()].filter(e=>e.stance==='opposes').map(e=>e.id)};
}

export function inspectObservationCase(c) {
 const a=adaptObservationCase(c);
 const result=evaluateEvidence(a.memories,{claimSubject:a.subject,claimObject:a.object});
 return {id:a.id,assessment:result.claim.assessment,activeSupportingIds:a.activeSupportingIds,activeOpposingIds:a.activeOpposingIds,sourceCount:a.memories.length,
  caveat:'Recency, exact-match filtering and reprint exclusion are performed by the adapter, not learned or inferred by Cognitive Lab.'};
}
