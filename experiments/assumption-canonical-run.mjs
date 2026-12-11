import {evaluateCanonical} from './assumption-canonical-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=evaluateCanonical();
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/canonical';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
