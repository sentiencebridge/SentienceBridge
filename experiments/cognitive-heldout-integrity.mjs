// Dataset integrity checks for an externally authored, blinded evaluation.
// These checks detect obvious leakage; they cannot prove a dataset is independent.
import {createHash} from 'node:crypto';
const canonical=value=>JSON.stringify(value);
const hash=value=>createHash('sha256').update(canonical(value)).digest('hex');
export function auditHeldOutDataset(cases,labels,{trainingFingerprints=[]}={}){
 if(!Array.isArray(cases)||!cases.length||cases.length>500||!Array.isArray(labels)||!Array.isArray(trainingFingerprints))throw new TypeError('Expected bounded cases, labels and fingerprints');
 const seenIds=new Set(),seenInputs=new Map(),training=new Set(trainingFingerprints);
 const findings=[];
 for(const item of cases){
  if(!item||typeof item.id!=='string'||seenIds.has(item.id))throw new TypeError('Invalid or duplicate case id');
  seenIds.add(item.id);
  if(Object.hasOwn(item,'expected')||Object.hasOwn(item,'label')||Object.hasOwn(item,'answer'))findings.push({id:item.id,type:'label-leakage'});
  const fingerprint=hash({claimSubject:item.claimSubject,claimObject:item.claimObject,memories:item.memories});
  if(seenInputs.has(fingerprint))findings.push({id:item.id,type:'duplicate-input',duplicateOf:seenInputs.get(fingerprint)});
  else seenInputs.set(fingerprint,item.id);
  if(training.has(fingerprint))findings.push({id:item.id,type:'known-training-overlap'});
 }
 const labelIds=new Set();
 for(const label of labels){
  if(!label||typeof label.id!=='string'||labelIds.has(label.id))throw new TypeError('Invalid or duplicate label id');
  labelIds.add(label.id);
 }
 for(const id of seenIds)if(!labelIds.has(id))findings.push({id,type:'missing-label'});
 for(const id of labelIds)if(!seenIds.has(id))findings.push({id,type:'orphan-label'});
 return {caseCount:cases.length,labelCount:labels.length,findings,passesBasicIntegrity:findings.length===0,
  fingerprints:[...seenInputs.keys()],
  caveat:'Passing basic integrity checks does not prove labels are accurate, independently authored, unseen during development, or free of semantic duplicates.'};
}
