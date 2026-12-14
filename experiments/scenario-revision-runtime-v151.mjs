import {boundedAssessment} from './scenario-revision-calibration-v150.test.mjs';
// Historical-only advisory assessment. Each independent stream contributes one
// representative fixed observation. No live query truth or deployment authority.
export function assessHistory(cal,confirmation){
 const fail=()=>({action:'abstain',eligible:false,guarantee:false});
 try{
  const make=rows=>{if(!Array.isArray(rows)||rows.length>4096)throw Error('rows');const m=new Map();for(const r of rows){if(!r||typeof r.group!=='string'||!Number.isFinite(r.confidence)||r.confidence<0||r.confidence>1||typeof r.correct!=='boolean')throw Error('row');if(!m.has(r.group))m.set(r.group,[]);m.get(r.group).push({sampleId:r.sampleId,streamId:r.streamId,originId:r.originId,evidenceSha256:r.evidenceSha256,confidence:r.confidence,correct:r.correct})}return m};
  const r=boundedAssessment(make(cal),make(confirmation));return {action:r.action==='review-supported'?'review-supported':'abstain',eligible:r.eligible===true,guarantee:false};
 }catch{return fail()}
}
