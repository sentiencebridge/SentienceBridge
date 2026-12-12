// Synthetic reciprocal-learning pilot. Only public packets go to the neural
// model. The simulated external identity oracle remains in the evaluator.
import {makeLearningPacket} from './cognitive-language-interface.mjs';
import {makeOutcomeEvaluation} from './assumption-outcome-evaluation.mjs';
import {makeRobustEvaluation,omitWitnesses} from './assumption-robust-evaluation.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {buildEnvironments,summarizeEnvironments,resolvedInput,rawAssessment} from './cognitive-assumption-environments.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const aliases=['Aster','Bramble','Clover','Dahlia','Elder','Fern','Gardenia','Heather','Iris','Jasmine','Lavender','Magnolia'];
export function cases(models=trainRobust()){
 const out=[];
 for(const [split,episodes] of Object.entries({calibration:makeOutcomeEvaluation(),test:makeRobustEvaluation().map((ep,i)=>omitWitnesses(ep,'eligible-omission',i))})){
  for(const [i,original] of episodes.entries()){
   const ep=structuredClone(original);
   if(split==='test'){
    const old=ep.input.claim.subject,subject=aliases[i%aliases.length];
    ep.input.claim.subject=subject;
    for(const m of [...ep.input.initial,...ep.input.history.flatMap(p=>p.observations)])m.text=m.text.replace(old,subject);
   }
   let input=ep.input;
   for(let stage=0;stage<2;stage++){
    const packet=makeLearningPacket(input,models);
    const id=split+'_'+i+'_'+stage;
    out.push({id,split,stage,packet,input:structuredClone(input),truthOrigins:ep.truthOrigins});
    if(!packet.nextResearch)break;
    const q=packet.nextResearch.reportId;
    input=resolvedInput(input,{[q]:ep.truthOrigins[q]});
   }
  }
 }
 return out;
}
export function publicRows(cs){
 return cs.map(c=>({id:c.id,intent:'research',context:{claim:c.packet.claim,evidence:c.packet.evidence.map(({id,excerpt,declaredOrigin})=>({id,excerpt,declaredOrigin}))}}));
}
const normalize=s=>typeof s==='string'?s.trim().toLowerCase().replace(/\s+/g,' '):'';
export function parseProposal(actual,packet){
 const a=normalize(actual);
 if(a==='no check selected.')return {valid:true,id:null};
 const match=/^check the (first|second) report\.$/.exec(a);
 if(!match)return {valid:false,id:null};
 const id='mem_'+match[1];
 return packet.unresolvedIds.includes(id)?{valid:true,id}:{valid:false,id:null};
}
// Each candidate is evaluated in a separate simulated trial. Revelation is
// a trusted simulator event, not a claim made by the neural model.
export function trial(c,id,cost=.15){
 if(id!==null&&!c.packet.unresolvedIds.includes(id))throw Error('Invalid query');
 const target=rawAssessment(resolvedInput(c.input,c.truthOrigins));
 const input=id===null?c.input:resolvedInput(c.input,{[id]:c.truthOrigins[id]});
 const summary=summarizeEnvironments(buildEnvironments(input));
 if(!summary.complete)throw Error('Incomplete assessment');
 const correct=summary.assessment===target;
 return {id,assessment:summary.assessment,correct,unsupported:!correct&&summary.assessment!=='provenance-undetermined',utility:Number(correct)-(id===null?0:cost)};
}
const group=c=>String(c.packet.unresolvedIds.length)+'|'+(c.packet.nextResearch?'query':'stop');
export function calibrate(cs,proposals){
 const stats={};
 for(const c of cs.filter(c=>c.split==='calibration')){
  const p=parseProposal(proposals[c.id],c.packet),b=c.packet.nextResearch?.reportId??null;
  if(!p.valid||p.id===b)continue;
  const x=stats[group(c)]??={n:0,gain:0};
  x.n++;x.gain+=trial(c,p.id).utility-trial(c,b).utility;
 }
 return Object.fromEntries(Object.entries(stats).map(([k,v])=>[k,{...v,shrunkGain:v.gain/(v.n+4),trust:v.n>=4&&v.gain/(v.n+4)>.05}]));
}
export function evaluateReciprocal(cs,proposals){
 if(cs.some(c=>!Object.hasOwn(proposals,c.id)||typeof proposals[c.id]!=='string'))throw Error('Missing neural outputs');
 const before=modelHash(cs),trust=calibrate(cs,proposals),hash=modelHash(trust),rows=[];
 for(const c of cs.filter(c=>c.split==='test')){
  const p=parseProposal(proposals[c.id],c.packet),base=c.packet.nextResearch?.reportId??null;
  const chosen=p.valid&&trust[group(c)]?.trust?p.id:base;
  const options={symbolic:base,neural:p.valid?p.id:null,gated:chosen};
  for(const [mode,id] of Object.entries(options)){
   rows.push({caseId:c.id,stage:c.stage,mode,actual:proposals[c.id],valid:p.valid,proposal:p.id,baseline:base,overridden:mode==='gated'&&id!==base,...trial(c,id)});
  }
 }
 if(before!==modelHash(cs)||hash!==modelHash(trust))throw Error('Mutation');
 const aggregate=Object.fromEntries(['symbolic','neural','gated'].map(mode=>{
  const r=rows.filter(x=>x.mode===mode);
  return [mode,{total:r.length,correct:r.filter(x=>x.correct).length,unsupported:r.filter(x=>x.unsupported).length,requests:r.filter(x=>x.id!==null).length,utility:r.reduce((s,x)=>s+x.utility,0),validProposals:r.filter(x=>x.valid).length,overrides:r.filter(x=>x.overridden).length}];
 }));
 return {protocol:'reciprocal-proposals-v1',synthetic:true,calibration:cs.filter(c=>c.split==='calibration').length,test:cs.filter(c=>c.split==='test').length,trust,overall:aggregate,rows,caveat:'Frozen V3 evidence-only neural checkpoint; projection excludes computed recommendation, assessment and verification labels. Calibration uses separately simulated paired query outcomes, not online learning. Calibration scenes were used for V3 validation; test uses familiar structural families with renamed subjects. No actual source authentication, real-world learning or neural weight update. Only validated unresolved report identifiers can trigger simulated queries. Evidence engine, not neural text, determines conclusions.'};
}
