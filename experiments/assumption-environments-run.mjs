import {evaluateEnvironments} from './assumption-environments-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=evaluateEnvironments();
console.log(JSON.stringify(summary));
for(const row of rows.filter(r=>r.family==='joint-corroboration'&&r.episode==='assumption_1_0').slice(0,3))console.log(JSON.stringify({example:row}));
const dir=process.argv[2]||'/tmp/assumption-environments';mkdirSync(dir,{recursive:true});
writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));
writeFileSync(join(dir,'revision-traces.json'),JSON.stringify(rows,null,2));
