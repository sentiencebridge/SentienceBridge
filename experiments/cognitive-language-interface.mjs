// Synthetic, read-only cognitive-to-language interface. The packet reports
// model assessments, not ground truth. No neural model or production services.
import {buildEnvironments,summarizeEnvironments} from './cognitive-assumption-environments.mjs';
import {chooseRobust} from './cognitive-assumption-robust.mjs';
const copy=structuredClone;
const PHRASES={
 'provisionally-supported':'provisionally supported',
 'provisionally-rejected':'provisionally rejected',
 'insufficient-independent-evidence':'not established by independent evidence',
 'contested':'contested',
 'unassessed':'not yet assessed',
 'provenance-undetermined':'undetermined because source identities are uncertain'
};
export function makeLearningPacket(input,models){
 const before=JSON.stringify(input),table=buildEnvironments(input),view=summarizeEnvironments(table);
 const plan=chooseRobust(input,table,models,'robust-cost');
 const ledger=new Map(input.ledger.records.map(r=>[r.reportId,r]));
 const evidence=[{observations:input.initial,events:input.initialEvents},...input.history].flatMap(p=>p.observations).map(m=>{
  const row=ledger.get(m.id);
  return {id:m.id,excerpt:m.text,source:m.source,declaredOrigin:m.origin??m.source,
   identityStatus:row?.status??'unattested',verifiedOrigin:row?.status==='verified'?row.origin:null};
 });
 const packet={schema:'cognitive-language-v1',synthetic:true,claim:{...input.claim},evidence,
  assessment:view.assessment,reason:view.reason,complete:view.complete,possibleAssessments:view.possible,
  unresolvedIds:input.ledger.records.filter(r=>r.status==='disputed').map(r=>r.reportId).sort(),
  modeledWorldCount:view.worldCount,conditionalLabels:copy(view.labels),
  nextResearch:plan.id?{kind:'identity-resolution',reportId:plan.id,estimatedValue:plan.features.find(x=>x.id===plan.id)?.expectedSuccess??null}:null,
  researchReason:plan.reason};
 if(JSON.stringify(input)!==before)throw Error('Input mutated');
 return packet;
}
const templates={
 train:{
  assessment:['What is the current assessment?','What can we conclude from this evidence?'],
  uncertainty:['What uncertainty remains?','Which source identities are unresolved?'],
  evidence:['Quote the first observed report.','What did the first report actually say?'],
  research:['What should we investigate next?','Is another identity query worthwhile?']},
 validation:{
  assessment:['How does the evidence currently bear on this claim?'],
  uncertainty:['Which assumptions still need clarification?'],
  evidence:['Give the exact wording of the first observation.'],
  research:['Identify the next worthwhile investigation.']},
 test:{
  assessment:['State the provisional conclusion without overstating it.'],
  uncertainty:['What prevents a more definite conclusion?'],
  evidence:['Repeat the initial source passage, not an inference.'],
  research:['Which identity check would be useful now, if any?']}
};
export function verbalize(packet,intent,variant=0){
 const phrase=PHRASES[packet.assessment];
 if(!phrase)throw Error('Unknown assessment');
 const label=packet.claim.subject+' '+packet.claim.object.toLowerCase();
 if(intent==='assessment')return variant%2===0?
  'The modeled claim about '+label+' is '+phrase+'.':
  'On the available modeled evidence, '+label+' is '+phrase+'.';
 if(intent==='uncertainty'){
  const ids=packet.unresolvedIds;
  if(!ids.length)return 'No report identity is currently disputed; that does not establish real-world truth.';
  return variant%2===0?
   'The identities of '+ids.join(' and ')+' remain disputed. The modeled assessment is '+phrase+'.':
   'Unresolved reports: '+ids.join(', ')+'. The modeled assessment is '+phrase+'.';
 }
 if(intent==='evidence'){
  const e=packet.evidence[0];if(!e)return 'No report has been observed.';
  return 'Report '+e.id+' states: "'+e.excerpt+'" This is a source statement, not independently established truth.';
 }
 if(intent==='research'){
  if(!packet.nextResearch)return 'No further identity query is selected under the current research policy.';
  return variant%2===0?'Investigate the identity of '+packet.nextResearch.reportId+'. Its identity is not yet verified.':
   'The next proposed check concerns '+packet.nextResearch.reportId+'. This is a research proposal, not a finding.';
 }
 throw Error('Unknown intent');
}
export function languageExamples(packet,split,exampleId){
 if(!templates[split])throw Error('Unknown split');
 return Object.entries(templates[split]).flatMap(([intent,qs])=>qs.map((question,i)=>({
  id:exampleId+'_'+intent+'_'+i,split,intent,question,context:packet,
  answer:verbalize(packet,intent,split==='train'?i:split==='validation'?0:1)
 })));
}
