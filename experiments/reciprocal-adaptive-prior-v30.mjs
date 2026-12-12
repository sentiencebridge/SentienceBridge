import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {adaptiveDesign} from './reciprocal-adaptive-prior.mjs';
const dir=process.argv[2],source=JSON.parse(readFileSync(join(dir,'exact_calibration_summary.json'),'utf8'));
const priors={balanced:[1/3,1/3,1/3],unreliable:[.8,.15,.05],reliable:[.05,.15,.8],moderate:[.15,.7,.15]};
const results=[];
for(const kind of ['lexical','neural'])for(const cost of [.01,.05,.15]){
 const regimes=[.55,.75,.95].map(accuracy=>{
  const rows=source.report.filter(r=>r.kind===kind&&r.accuracy===accuracy);
  return {accuracy,baseline:rows[0].baseline,fixed:rows[0].fixed,counts:Object.fromEntries(rows.map(r=>[r.n,r.conditional.map(c=>c.expectedUtility)]))};
 });
 const candidates=Object.entries(priors).map(([name,prior])=>({name,...adaptiveDesign(regimes.map((r,i)=>({...r,prior:prior[i]})),cost)}));
 const outcomes=Object.entries(priors).map(([name,prior])=>{
  const scores=candidates.map(c=>({policy:c.name,utility:c.perRegime.reduce((s,r,i)=>s+prior[i]*r.utility,0),samples:c.perRegime.reduce((s,r,i)=>s+prior[i]*r.samples,0)}));
  const best=Math.max(...scores.map(s=>s.utility));
  return {name,scores:scores.map(s=>({...s,regret:best-s.utility}))};
 });
 const regret=candidates.map(c=>({policy:c.name,start:c.start.action,worstRegret:Math.max(...outcomes.map(o=>o.scores.find(s=>s.policy===c.name).regret))})).sort((a,b)=>a.worstRegret-b.worstRegret);
 results.push({kind,cost,outcomes,regret});
}
const report={protocol:'adaptive-calibration-prior-shift-v30',results,caveat:'Retrospective V28 utility table, policies designed under four stated priors and evaluated under each same set of priors. Worst regret relative to these candidate policies, not globally optimal robust planning. No new independent environments, no online adaptation, no deployment.'};
console.log(JSON.stringify({...report,results:results.map(({outcomes,...r})=>r)}));writeFileSync(join(dir,'prior_shift_summary.json'),JSON.stringify(report,null,2));
