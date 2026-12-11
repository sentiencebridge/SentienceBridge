import {runPlanningBenchmark} from './research-planning-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=runPlanningBenchmark();
console.log(JSON.stringify({summary}));
for(const family of ['false-consensus','expired-evidence','conflicting-evidence']){
 const sample=rows.find(r=>r.family===family);
 console.log(JSON.stringify({family,examples:rows.filter(r=>r.episode===sample.episode&&r.seed===sample.seed).map(r=>({policy:r.policy,records:r.records.map(x=>({request:x.request,selection:x.selection,plan:x.plan,assessment:x.assessment,correct:x.correct}))}))}));
}
const dir=process.argv[2]||'/tmp/research-planning';
mkdirSync(dir,{recursive:true});
writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));
writeFileSync(join(dir,'traces.json'),JSON.stringify(rows,null,2));
