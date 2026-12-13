import {runBenchmark} from './integrated-cycle-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const result=runBenchmark();
const {records,...summary}=result;
console.log(JSON.stringify({summary}));
for(const family of Object.keys(result.byFamily)){
 const episode=records.find(r=>r.family===family).episode;
 console.log(JSON.stringify({family,example:records.filter(r=>r.episode===episode)}));
}
const out=process.argv[2]||'/tmp/cognitive-benchmark';
mkdirSync(out,{recursive:true});
writeFileSync(join(out,'summary.json'),JSON.stringify(summary,null,2));
writeFileSync(join(out,'predictions.json'),JSON.stringify(records,null,2));
