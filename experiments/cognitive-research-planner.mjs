// Bounded model-based research planning. Hypothetical outcomes are assumptions,
// not access to simulator payloads. No network or action execution here.
import {buildEvidenceGraph} from './cognitive-evidence-graph.mjs';
const origin=m=>m.origin||m.source;
const clamp=(x,a=.01,b=.99)=>Math.max(a,Math.min(b,x));
const entropy=p=>{p=clamp(p);return -p*Math.log2(p)-(1-p)*Math.log2(1-p)};
const logit=p=>Math.log(clamp(p)/(1-clamp(p)));
const sigmoid=x=>1/(1+Math.exp(-x));
export function planningState(state,report){
 const claim=report.claim,active=new Set(claim.activeMemoryIds),votes=[];
 const subject=claim.subject,object=claim.object;
 for(const m of state.memory.filter(m=>active.has(m.id))){
  for(const e of buildEvidenceGraph([m])){
   if(e.subject!==subject||e.object!==object||e.modality!=='asserted'||!['supports','contradicts'].includes(e.predicate))continue;
   if(!votes.some(v=>v.origin===origin(m)&&v.sign===(e.predicate==='supports'?1:-1)))
    votes.push({id:m.id,origin:origin(m),sign:e.predicate==='supports'?1:-1});
  }
 }
 return {votes,audits:Object.fromEntries(claim.sourceEstimates.map(x=>[x.origin,{samples:x.samples,estimate:x.estimate,excluded:x.excluded}]))};
}
function posterior(s){
 // Symmetric prior and independent-origin noisy-report likelihood.
 // Opposed claims from one origin are withheld; reliability is capped to
 // avoid treating synthetic metadata as certainty.
 let odds=0;
 for(const o of new Set(s.votes.map(v=>v.origin))){
  const vs=s.votes.filter(v=>v.origin===o);
  if(new Set(vs.map(v=>v.sign)).size!==1)continue;
  const r=s.audits[o]?.samples>=3?clamp(s.audits[o].estimate,.51,.90):.65;
  odds+=vs[0].sign*logit(r);
 }
 return sigmoid(odds);
}
function stateValue(s){
 const p=posterior(s),plus=new Set(s.votes.filter(v=>v.sign===1).map(v=>v.origin)),
 minus=new Set(s.votes.filter(v=>v.sign===-1).map(v=>v.origin));
 const pos=[...plus].filter(o=>!minus.has(o)).length,neg=[...minus].filter(o=>!plus.has(o)).length;
 // Utility balances information, independent corroboration, conflict resolution,
 // and an incentive to check the provenance of evidence already used.
 const resolved=(pos>=2&&neg===0)||(neg>=2&&pos===0);
 const unchecked=new Set(s.votes.filter(v=>!(s.audits[v.origin]?.samples>=3)).map(v=>v.origin)).size;
 const verified=new Set(s.votes.filter(v=>s.audits[v.origin]?.samples>=3).map(v=>v.origin)).size;
 return (1-entropy(p))+.60*Number(resolved)+.13*Math.min(3,Math.max(pos,neg))
  -.20*Math.min(pos,neg)-.09*unchecked+.13*verified;
}
function outcomes(s,d){
 const p=posterior(s),copy=()=>structuredClone(s),rows=[];
 const push=(prob,next)=>{if(prob>0)rows.push({prob,next})};
 if(d.topic!=='target')return [{prob:1,next:copy()}];
 const known=s.votes.filter(v=>v.origin===d.origin),byId=s.votes.find(v=>v.id===d.memoryId);
 if(d.kind==='report'){
  if(known.length||s.audits[d.origin]?.excluded)return [{prob:1,next:copy()}];
  // Assumed report accuracy .70; .35 chance a lead is inconclusive.
  const q=.7*p+.3*(1-p);
  push(.35,copy());
  for(const [sign,prob] of [[1,.65*q],[-1,.65*(1-q)]]){
   const n=copy();n.votes.push({id:'hyp_'+d.id,origin:d.origin,sign});push(prob,n);
  }
 }else if(d.kind==='audit'&&known.length&&!(s.audits[d.origin]?.samples>=3)){
  // Estimate the probability a current claim is inaccurate from competing
  // evidence, without using the hidden actual truth.
  const rest=copy();rest.votes=rest.votes.filter(v=>v.origin!==d.origin);
  const r=posterior(rest),sign=known[0].sign;
  const drop=.25+.45*(sign===1?1-r:r);
  const removed=copy();removed.votes=removed.votes.filter(v=>v.origin!==d.origin);
  removed.audits[d.origin]={samples:3,estimate:.2,excluded:true};
  const kept=copy();kept.audits[d.origin]={samples:3,estimate:.8,excluded:false};
  push(drop,removed);push(1-drop,kept);
 }else if(d.kind==='validity'&&byId){
  const n=copy();n.votes=n.votes.filter(v=>v.id!==d.memoryId);
  push(.8,n);push(.2,copy());
 }else if(d.kind==='revision'&&byId){
  const n=copy();n.votes=n.votes.filter(v=>v.id!==d.memoryId);
  n.votes.push({...byId,id:'hyp_'+d.id,sign:-byId.sign});
  push(.75,n);push(.25,copy());
 }else push(1,copy());
 return rows;
}
export function estimatedInformationGain(s,d){
 // Entropy reduction under the stated hypothetical outcome model; it may be
 // negative because validity checks can appropriately increase uncertainty.
 return entropy(posterior(s))-outcomes(s,d).reduce((sum,o)=>sum+o.prob*entropy(posterior(o.next)),0);
}
function evaluateSequence(s,sequence){
 if(!sequence.length)return stateValue(s);
 const [d,...rest]=sequence;
 return outcomes(s,d).reduce((sum,o)=>sum+o.prob*(rest.length?.20*stateValue(o.next)+.80*evaluateSequence(o.next,rest):stateValue(o.next)),0);
}
export function planResearch(descriptors,state,report,remaining,{horizon=2,firstIds=null}={}){
 if(!Array.isArray(descriptors)||!descriptors.length||descriptors.length>16||!Number.isInteger(remaining)||remaining<1)throw Error('Invalid planning bounds');
 if(!Number.isInteger(horizon)||horizon<1||horizon>2)throw Error('Horizon must be one or two');
 const depth=Math.min(horizon,remaining,descriptors.length),s=planningState(state,report);
 if(firstIds!==null&&(!Array.isArray(firstIds)||!firstIds.length||firstIds.some(id=>!descriptors.some(d=>d.id===id))))throw Error('Invalid first-action constraint');
 const eligible=firstIds===null?descriptors:descriptors.filter(d=>firstIds.includes(d.id));
 let best=null;
 for(const first of eligible){
  const sequences=depth===1?[[first]]:descriptors.filter(d=>d.id!==first.id).map(second=>[first,second]);
  for(const sequence of sequences){
   const gain=estimatedInformationGain(s,first);
   // Prefer an informative first action and evaluate combinations, not just
   // each lead's local score. Small relevance penalty avoids no-op distractors.
   const utility=evaluateSequence(s,sequence)-stateValue(s)+.10*gain-.05*sequence.filter(d=>d.topic!=='target').length;
   if(!best||utility>best.utility+1e-12)best={id:first.id,sequence:sequence.map(d=>d.id),utility,estimatedInformationGain:gain,horizon:depth};
  }
 }
 return best;
}
