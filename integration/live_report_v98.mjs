import {analyzeOwnerMemoryState} from './live_graph_adapter_v98.mjs';
import {verifySourceClaims} from './live_owner_claims_v95.mjs';
const canonical=x=>x===null||typeof x!=='object'?JSON.stringify(x):Array.isArray(x)?'['+x.map(canonical).join(',')+']':'{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
// Recompute path and modalities from the same memory view; quote matching alone cannot validate relation claims.
export function verifyLiveReport(report,state,start,end){
 try{
  if(typeof start!=='string'||typeof end!=='string'||!start.trim()||!end.trim()||start.length>80||end.length>80||report?.status!=='experimental'||report.start!==start.trim()||report.end!==end.trim())return null;
  const checked=verifySourceClaims(report,state);if(!checked)return null;
  const expected=analyzeOwnerMemoryState(state,{start:start.trim(),end:end.trim()},{maxMemories:100});
  for(const k of ['paths','graph','contradictions','uncertainty'])if(canonical(report[k])!==canonical(expected[k]))return null;
  return {...checked,verified:'deployed_extractor_recomputed_from_matching_memory_view',decision:null,authority:false};
 }catch{return null;}
}
