// Progress-sensitive thresholds over the frozen paired switching-value model.
// All inputs are observable; no correctness labels or unrevealed packets.
import {planningState} from './cognitive-research-planner.mjs';
import {observableContext} from './cognitive-strategy-self-model.mjs';
import {decideSwitch} from './cognitive-switch-value.mjs';
const sort=a=>[...a].sort();
export function progressSnapshot(state,report){
 const s=planningState(state,report),claim=report.claim;
 const votes=sort(s.votes.map(v=>v.origin+':'+v.sign));
 const relevantOrigins=new Set(s.votes.map(v=>v.origin));
 // Include exclusions of formerly relevant asserted records.
 const relevantExcluded=claim.excluded.map(e=>e.id).sort();
 const audits=Object.entries(s.audits).filter(([o])=>relevantOrigins.has(o)).map(([o,a])=>o+':'+a.samples+':'+a.estimate).sort();
 return {assessment:claim.assessment,votes,audits,excluded:relevantExcluded};
}
export function observedProgress(before,after){
 const changes=['assessment','votes','audits','excluded'].filter(k=>JSON.stringify(before[k])!==JSON.stringify(after[k]));
 // A contradictory observation counts as information, not necessarily progress
 // toward a correct decision. No-change checks and irrelevant leads count as stagnation.
 return {informative:changes.length>0,changes};
}
export function thresholdFor({context,remaining,stagnation,lastInformative,mode='adaptive'}){
 if(!/^(gap|conflict|settled)\|(lifecycle|audit|reports|other)$/.test(context)||
 !Number.isInteger(remaining)||remaining<1||remaining>4||!Number.isInteger(stagnation)||stagnation<0||
 typeof lastInformative!=='boolean')throw Error('Invalid threshold features');
 if(mode==='low-fixed')return {cost:0,margin:.01,reason:'fixed-low-threshold'};
 if(mode==='uncertainty-only')return context.startsWith('settled|')?{cost:.08,margin:.04,reason:'settled'}:{cost:.02,margin:.02,reason:'unresolved'};
 if(mode!=='adaptive')throw Error('Unknown threshold mode');
 const unresolved=!context.startsWith('settled|');
 // High stability while evidence is developing; relax thresholds when
 // unresolved and acquisition stops changing relevant evidence.
 if(unresolved&&stagnation>=2)return {cost:0,margin:.01,reason:'persistent-stagnation'};
 if(unresolved&&stagnation>=1)return {cost:.01,margin:.02,reason:'unresolved-stagnation'};
 if(unresolved&&remaining===1)return {cost:.02,margin:.02,reason:'last-chance-unresolved'};
 if(unresolved)return {cost:.04,margin:.03,reason:'unresolved-informative'};
 return {cost:.10,margin:.04,reason:'protect-settled-assessment'};
}
export function adaptiveDecision(models,descriptors,state,report,remaining,previous,switches,progress,mode='adaptive'){
 const context=observableContext(descriptors,state,report);
 const threshold=thresholdFor({context,remaining,...progress,mode});
 return {...decideSwitch(models.switch,models.static,context,remaining,previous,switches,{cost:threshold.cost,margin:threshold.margin,maxSwitches:1}),
 threshold,progress:structuredClone(progress)};
}
