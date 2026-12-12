import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {adaptiveDesign} from './reciprocal-adaptive-prior.mjs';
import {regretDesign} from './reciprocal-calibration-regret.mjs';
const dir=process.argv[2],source=JSON.parse(readFileSync(join(dir,'exact_calibration_summary.json'),'utf8'));
const priors={balanced:[1/3,1/3,1/3],unreliable:[.8,.15,.05],reliable:[.05,.15,.8],moderate:[.15,.7,.15]};
const results=[];
for(const kind of ['lexical','neural'])for(const cost of [.01,.05,.15]){
 const regimes=[.55,.75,.95].map(accuracy=>{
  const rows=source.report.filter(r=>r.kind===kind&&r.accuracy===accuracy);
  return {accuracy,baseline:rows[0].baseline,fixed:rows[0].fixed,counts:Object.fromEntries(rows.map(r=>[r.n,r.conditional.map(c=>c.expectedUtility)]))};
 });
 const policies=Object.entries(priors).map(([name,prior])=>({name,values:adaptiveDesign(regimes.map((r,i)=>({...r,prior:prior[i]})),cost).perRegime.map(r=>r.utility)}));
 policies.push({name:'no_check',values:regimes.map(r=>r.baseline)},{name:'fixed',values:regimes.map(r=>r.fixed)});
 const design=regretDesign(policies,20);results.push({kind,cost,policies,...design});
}
const report={protocol:'calibration-mixture-regret-v31',results,caveat:'Retrospective V28 utility table; minimax regret against six fixed candidate policies over all priors on three modeled regimes. Mixtures searched on 0.05 grid, not globally optimal policies. No independent environments, online adaptation, or deployment.'};
console.log(JSON.stringify(report));writeFileSync(join(dir,'mixture_summary.json'),JSON.stringify(report,null,2));
