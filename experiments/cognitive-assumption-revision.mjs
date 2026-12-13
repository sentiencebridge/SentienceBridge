// Experimental, synthetic-only belief revision after an externally verified
// identity is revealed. This module does not authenticate or discover sources.
import {buildEnvironments,summarizeEnvironments,resolvedInput} from './cognitive-assumption-environments.mjs';
const validOrigin=x=>typeof x==='string'&&/^synthetic:[a-z0-9_-]{1,80}$/i.test(x)&&!/^synthetic:novel_origin_/i.test(x);
const failure=reason=>({accepted:false,reason,input:null,table:null,summary:{assessment:'provenance-undetermined',complete:false,reason,worldCount:0,labels:[],possible:[]}});
export function reviseVerifiedOrigins(input,resolutions,{limit=128}={}){
 if(!input?.ledger||input.ledger.version!==1||!Array.isArray(input.ledger.records)||!resolutions||typeof resolutions!=='object'||Array.isArray(resolutions))return failure('invalid-input');
 const records=input.ledger.records;
 if(new Set(records.map(r=>r.reportId)).size!==records.length||records.some(r=>!['verified','disputed'].includes(r.status)||(r.status==='verified'&&!validOrigin(r.origin))))return failure('unsupported-ledger');
 const disputed=records.filter(r=>r.status==='disputed');
 if(disputed.length>2)return failure('unsupported-dispute-count');
 const packets=[{observations:input.initial,events:input.initialEvents},...input.history];
 if(disputed.some(r=>!packets.some(p=>p.observations.some(m=>m.id===r.reportId))))return failure('missing-observation');
 for(const [id,origin] of Object.entries(resolutions)){
  const entry=records.find(r=>r.reportId===id);
  if(!entry||!validOrigin(origin))return failure('invalid-resolution');
  if(entry.status==='verified'&&entry.origin!==origin)return failure('conflicting-verified-resolution');
 }
 const revised=resolvedInput(input,resolutions);
 const table=buildEnvironments(revised,{limit});
 const summary=summarizeEnvironments(table);
 if(!summary.complete)return failure(summary.reason);
 return {accepted:true,reason:'verified-resolution-recomputed',input:revised,table,summary};
}
