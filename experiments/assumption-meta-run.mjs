import {evaluateMeta} from './assumption-meta-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,probabilities,...summary}=evaluateMeta();
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/meta';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows,probabilities}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
