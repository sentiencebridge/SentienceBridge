import {reviseAndPlan} from './belief-update-v113.mjs';
// Compare several plausible likelihood models; recommend only agreement.
export function robustPlan(prior,scenarios,budget=2){
 if(!Array.isArray(scenarios)||scenarios.length<2||scenarios.length>8)throw Error('scenarios');
 const results=scenarios.map(s=>reviseAndPlan(prior,s.observations,s.experiments,budget));
 const ids=results.map(r=>r.plan?.recommendation?.id??null);
 return {recommendation:ids[0]&&ids.every(id=>id===ids[0])?ids[0]:null,scenarioRecommendations:ids,authority:false};
}