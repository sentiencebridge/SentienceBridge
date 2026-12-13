// A reproducible held-out evaluation runner. Predictions and labels are separate inputs.
// This module never trains, retrieves private memories, or calls a live model.
import {evaluateEvidence} from './cognitive-integrated-loop.mjs';
import {compareClaimPredictions} from './cognitive-integrated-evaluation.mjs';
import {buildEvidenceGraph} from './cognitive-evidence-graph.mjs';

const validLabels=new Set(['provisionally-supported','provisionally-rejected','contested','insufficient-independent-evidence','unassessed']);
export function predictHeldOutCases(cases){
 if(!Array.isArray(cases)||!cases.length||cases.length>500)throw new TypeError('Expected 1-500 held-out cases');
 const ids=new Set();
 return cases.map(c=>{
  if(!c||typeof c.id!=='string'||!/^[a-z][a-z0-9_-]{1,63}$/.test(c.id)||ids.has(c.id))throw new TypeError('Invalid or duplicate case id');
  if(['expected','label','answer','groundTruth'].some(k=>Object.hasOwn(c,k)))throw new TypeError('Prediction input contains an answer key');
  ids.add(c.id);
  if(!Array.isArray(c.memories)||typeof c.claimSubject!=='string'||typeof c.claimObject!=='string')throw new TypeError('Invalid held-out case');
  const candidate=evaluateEvidence(c.memories,{claimSubject:c.claimSubject,claimObject:c.claimObject}).claim.assessment;
  const edges=buildEvidenceGraph(c.memories);
  const first=edges.find(e=>e.subject===c.claimSubject.trim().toLowerCase()&&e.object===c.claimObject.trim().toLowerCase()&&e.modality==='asserted'&&['supports','contradicts'].includes(e.predicate));
  const control=first?(first.predicate==='supports'?'provisionally-supported':'provisionally-rejected'):'unassessed';
  return {id:c.id,control,candidate};
 });
}
export function gradeHeldOutPredictions(predictions,labels){
 if(!Array.isArray(predictions)||!Array.isArray(labels))throw new TypeError('Predictions and labels required');
 const groundTruth=new Map();
 for(const l of labels){
  if(!l||typeof l.id!=='string'||groundTruth.has(l.id)||!validLabels.has(l.expected))throw new TypeError('Invalid or duplicate ground-truth label');
  groundTruth.set(l.id,l.expected);
 }
 if(groundTruth.size!==predictions.length)throw new Error('Every prediction needs one held-out label');
 const control=[],candidate=[];
 for(const p of predictions){
  if(!groundTruth.has(p.id))throw new Error('Missing ground truth');
  const expected=groundTruth.get(p.id);
  control.push({id:p.id,expected,predicted:p.control});
  candidate.push({id:p.id,expected,predicted:p.candidate});
 }
 return compareClaimPredictions(control,candidate);
}
