import {runAcquisitionBenchmark} from './active-curiosity-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=runAcquisitionBenchmark();
console.log(JSON.stringify({summary}));
for(const f of Object.keys(summary.byFamily)){
 const ep=rows.find(r=>r.family===f).episode;
 console.log(JSON.stringify({family:f,examples:rows.filter(r=>r.episode===ep&&r.seed===rows.find(x=>x.episode===ep).seed).map(r=>({policy:r.policy,target:r.target,records:r.records.map(x=>({request:x.request,selection:x.selection,assessment:x.assessment,correct:x.correct,excluded:x.excluded}))}))}));
}
const dir=process.argv[2]||'/tmp/active-curiosity';
mkdirSync(dir,{recursive:true});
writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));
writeFileSync(join(dir,'traces.json'),JSON.stringify(rows,null,2));
