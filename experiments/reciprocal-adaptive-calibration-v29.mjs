import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {adaptiveDesign} from './reciprocal-adaptive-calibration.mjs';
const dir=process.argv[2],source=JSON.parse(readFileSync(join(dir,'exact_calibration_summary.json'),'utf8'));
const results=[];
for(const kind of ['lexical','neural']){
 const regimes=[.55,.75,.95].map(accuracy=>{
  const rows=source.report.filter(r=>r.kind===kind&&r.accuracy===accuracy);
  return {accuracy,baseline:rows[0].baseline,fixed:rows[0].fixed,counts:Object.fromEntries(rows.map(r=>[r.n,r.conditional.map(c=>c.expectedUtility)]))};
 });
 for(const cost of [0,.01,.05,.15,.5]){
  const result=adaptiveDesign(regimes,cost);
  const fixedOptions=['baseline','fixed',4,8].map(choice=>({choice,utility:regimes.reduce((sum,r)=>{
   if(typeof choice==='string')return sum+r[choice]/regimes.length;
   const row=source.report.find(v=>v.kind===kind&&v.accuracy===r.accuracy&&v.n===choice);
   return sum+(row.expectedUtility-choice*cost)/regimes.length;
  },0)}));
  results.push({kind,cost,...result,fixedOptions});
 }
}
const report={protocol:'adaptive-calibration-design-v29',results,caveat:'Retrospective decision design using V28 utilities from already examined synthetic environments, equal prior over three stationary accuracy regimes, 4 or 8 independent audited samples, known utility table. Not an independent test, actual learned stopping policy, or deployment; prospective validation required.'};
console.log(JSON.stringify({...report,results:results.map(({states,...r})=>r)}));writeFileSync(join(dir,'adaptive_summary.json'),JSON.stringify(report,null,2));
