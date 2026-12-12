import {buildEnvironments,summarizeEnvironments,rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {chooseResolution,resolutionFeatures} from './cognitive-assumption-value.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {assess} from './hybrid-planner-benchmark.mjs';
import {shuffle} from './active-curiosity-fixtures.mjs';
const MODES=['no-resolution','fixed','fixed-stop','entropy','invariance'];
export function chooseAction(table,mode,order){
 if(!MODES.includes(mode))throw Error('Unknown policy');
 const features=resolutionFeatures(table);
 if(mode==='no-resolution')return {id:null,features,reason:'no-resolution'};
 if(mode==='fixed')return {id:order[0]??null,features,reason:'fixed'};
 if(mode==='fixed-stop')return {id:features[0]?.before>1e-12?order[0]:null,features,reason:'fixed-stop'};
 return chooseResolution(table,{},mode);
}
export function evaluateResolution(episodes=makeResolutionEvaluation()){
 const rows=[],oracles=[];
 for(const [i,ep] of episodes.entries()){
  const table=buildEnvironments(ep.input);
  if(!table.complete)throw Error('Fixture overflow');
  const target=rawAssessment(resolvedInput(ep.input,ep.truthOrigins));
  const before=summarizeEnvironments(table);
  const possible=[null,...table.ids].map(id=>({id,correct:summarizeEnvironments(table,id?{[id]:ep.truthOrigins[id]}:{}).assessment===target}));
  for(const seed0 of [19103,23117,27101]){
   const seed=seed0+i*101,order=shuffle(table.ids,seed);
   for(const mode of MODES){
    const decision=chooseAction(table,mode,order);
    const resolved=decision.id?{[decision.id]:ep.truthOrigins[decision.id]}:{};
    const after=summarizeEnvironments(table,resolved);
    const grade=assess({claim:{assessment:after.assessment,activeMemoryIds:[],excluded:[]}},target,ep.truth);
    rows.push({episode:ep.id,family:ep.family,seed,mode,decision,resolved,before:before.assessment,after:after.assessment,target,
     request:Number(!!decision.id),correct:grade.correct,falseCommitment:grade.falseCommitment,unsupported:grade.unsupportedCommitment,
     worldCount:after.worldCount,abstained:after.assessment==='provenance-undetermined'});
   }
   oracles.push({episode:ep.id,seed,possible,anyCorrect:possible.some(x=>x.correct),zeroCostCorrect:possible[0].correct});
  }
 }
 const aggregate=rs=>Object.fromEntries(MODES.map(mode=>{
  const r=rs.filter(x=>x.mode===mode);
  return [mode,{correct:r.filter(x=>x.correct).length,total:r.length,accuracy:r.filter(x=>x.correct).length/r.length,
   requests:r.reduce((s,x)=>s+x.request,0),falseCommitments:r.filter(x=>x.falseCommitment).length,
   unsupportedCommitments:r.filter(x=>x.unsupported).length,abstentions:r.filter(x=>x.abstained).length}];
 }));
 const paired=Object.fromEntries(MODES.slice(1).map(mode=>{
  const ps=rows.filter(x=>x.mode===mode).map(x=>[x,rows.find(y=>y.mode==='fixed-stop'&&x.episode===y.episode&&x.seed===y.seed)]);
  return [mode,{improved:ps.filter(([x,y])=>x.correct&&!y.correct).length,regressed:ps.filter(([x,y])=>!x.correct&&y.correct).length}];
 }));
 return {protocol:'assumption-resolution-value-v1',synthetic:true,episodes:episodes.length,evalRuns:rows.length,overall:aggregate(rows),
 byFamily:Object.fromEntries([...new Set(rows.map(r=>r.family))].map(f=>[f,aggregate(rows.filter(r=>r.family===f))])),paired,
 oracle:{total:oracles.length,anyCorrect:oracles.filter(o=>o.anyCorrect).length,zeroCostCorrect:oracles.filter(o=>o.zeroCostCorrect).length},rows,oracles,
 caveat:'Fixed evidence and one optional externally supplied correct identity resolution. Target is fully corrected synthetic engine assessment. Uniform weight over finite named worlds is not a calibrated probability model; novel aliases can alter those weights. Three ordering seeds reuse worlds. Offline oracle sees hidden truth; online actions do not. No production changes.'};
}
