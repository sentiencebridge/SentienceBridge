// V10: independently check a proposed relation using replay-verified evidence.
import {reviewQuery} from './experience-v9.mjs';
import {detachedEpisode} from './experience-v8.mjs';
export function verifyRelation(c,w,j,request,q,proposed){
 const review=reviewQuery(c,w,j,request,q);
 if(review.status!=='available'||!['increase','decrease','equal'].includes(proposed))return Object.freeze({status:'abstain',authority:false,ingestion:false});
 const p=detachedEpisode(c,w,j,request);
 const [a,b]=review.evidenceIds.map(id=>p.events.find(e=>e.evidenceId===id).growth[q[2]]);
 const relation=b>a?'increase':b<a?'decrease':'equal';
 return Object.freeze({status:relation===proposed?'consistent':'contradicted',evidenceIds:review.evidenceIds,authority:false,ingestion:false});
}
