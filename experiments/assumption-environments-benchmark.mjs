import {buildEnvironments,summarizeEnvironments,rawAssessment,withheldAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {assess} from './hybrid-planner-benchmark.mjs';
const decisive=a=>['provisionally-supported','provisionally-rejected'].includes(a);
export function evaluateEnvironments(episodes=makeAssumptionEvaluation()){
 const rows=[];
 for(const ep of episodes){
  const table=buildEnvironments(ep.input),target=rawAssessment(resolvedInput(ep.input,ep.truthOrigins));
  if(!table.complete)throw Error('Unexpected fixture overflow');
  for(const order of [table.ids,[...table.ids].reverse()]){
   const resolved={};
   for(let stage=0;stage<=order.length;stage++){
    const current=resolvedInput(ep.input,resolved),cached=summarizeEnvironments(table,resolved);
    const fresh=summarizeEnvironments(buildEnvironments(current));
    const raw=rawAssessment(current),withhold=withheldAssessment(current);
    const graded=a=>assess({claim:{assessment:a,activeMemoryIds:[],excluded:[]}},target,ep.truth);
    const compatible=table.worlds.filter(w=>Object.entries(resolved).every(([id,o])=>w.assumptions[id]===o));
    const labelsSound=cached.labels.every(l=>compatible.filter(w=>Object.entries(l.assumptions).every(([id,o])=>w.assumptions[id]===o)).every(w=>w.assessment===l.assessment));
    const labelsCover=compatible.every(w=>cached.labels.some(l=>l.assessment===w.assessment&&Object.entries(l.assumptions).every(([id,o])=>w.assumptions[id]===o)));
    rows.push({episode:ep.id,family:ep.family,order,stage,resolved:structuredClone(resolved),target,raw:graded(raw),withhold:graded(withhold),conditional:graded(cached.assessment),
     cached,freshAgreement:cached.assessment===fresh.assessment&&JSON.stringify(cached.possible)===JSON.stringify(fresh.possible),
     labelsSound,labelsCover,actualWorldCovered:compatible.some(w=>table.ids.every(id=>w.assumptions[id]===ep.truthOrigins[id])),originalWorldCount:table.worlds.length});
    if(stage<order.length)resolved[order[stage]]=ep.truthOrigins[order[stage]];
   }
  }
 }
 const summary=rs=>({cases:rs.length,rawCorrect:rs.filter(r=>r.raw.correct).length,withholdCorrect:rs.filter(r=>r.withhold.correct).length,conditionalCorrect:rs.filter(r=>r.conditional.correct).length,
  rawUnsupported:rs.filter(r=>r.raw.unsupportedCommitment).length,withholdUnsupported:rs.filter(r=>r.withhold.unsupportedCommitment).length,conditionalUnsupported:rs.filter(r=>r.conditional.unsupportedCommitment).length,
  rawFalse:rs.filter(r=>r.raw.falseCommitment).length,withholdFalse:rs.filter(r=>r.withhold.falseCommitment).length,conditionalFalse:rs.filter(r=>r.conditional.falseCommitment).length,
  invariant:rs.filter(r=>r.cached.reason==='invariant').length,abstained:rs.filter(r=>r.cached.assessment==='provenance-undetermined').length,
  freshAgreement:rs.filter(r=>r.freshAgreement).length,soundLabels:rs.filter(r=>r.labelsSound).length,coveredLabels:rs.filter(r=>r.labelsCover).length,actualWorldCovered:rs.filter(r=>r.actualWorldCovered).length,
  meanWorlds:rs.reduce((s,r)=>s+r.cached.worldCount,0)/rs.length,meanLabels:rs.reduce((s,r)=>s+r.cached.labels.length,0)/rs.length});
 return {protocol:'bounded-assumption-environments-v1',synthetic:true,episodes:episodes.length,stageEvaluations:rows.length,overall:summary(rows),
 byStage:Object.fromEntries([0,1,2].map(s=>[s,summary(rows.filter(r=>r.stage===s))])),
 byFamily:Object.fromEntries([...new Set(rows.map(r=>r.family))].map(f=>[f,summary(rows.filter(r=>r.family===f))])),rows,
 caveat:'Fixed acquired evidence, two disputed reports, two orderings of externally supplied true identity resolutions. Targets are assessments of the fully corrected synthetic evidence, not independent real-world truth; abstentions count as incorrect. Stage zero and final stage repeat across orders. No acquisition policy, learned weights, or real authentication. Cached filtering valid only when observations and audits are unchanged.'};
}
