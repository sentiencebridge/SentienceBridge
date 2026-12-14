// V9: verify a proposed structured query against available observations, not semantic intent.
import {detachedEpisode} from './experience-v8.mjs';
export function reviewQuery(c,w,j,request,query){
 const p=detachedEpisode(c,w,j,request);
 const valid=Array.isArray(query)&&query.length===3&&query.every(Number.isInteger)&&[0,1].includes(query[2])&&query[0]>=0&&query[0]<query[1]&&query[1]<6;
 const matches=valid?query.slice(0,2).map(i=>p.events.find(e=>e.sequence===i+2)):[];
 const ok=p.status==='review-required'&&valid&&matches.every(Boolean);
 return Object.freeze({status:ok?'available':'insufficient-evidence',evidenceIds:Object.freeze(ok?matches.map(e=>e.evidenceId):[]),scopeAssessment:'unassessed',authority:false,ingestion:false});
}
