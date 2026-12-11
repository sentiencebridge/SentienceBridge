import {runTemporalBenchmark} from './temporal-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {records,...summary}=runTemporalBenchmark();
console.log(JSON.stringify({summary}));
for(const family of ['false-consensus','condition-shift','source-correction']){
 const id=records.find(r=>r.family===family).episode;
 console.log(JSON.stringify({family,example:records.filter(r=>r.episode===id).map(r=>({cycle:r.cycle,expected:r.results.combined.expected,unchanged:r.results.unchanged.assessment,combined:r.results.combined.assessment,excluded:r.results.combined.excluded}))}));
}
const dir=process.argv[2]||'/tmp/temporal-benchmark';
mkdirSync(dir,{recursive:true});
writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));
writeFileSync(join(dir,'predictions.json'),JSON.stringify(records,null,2));
