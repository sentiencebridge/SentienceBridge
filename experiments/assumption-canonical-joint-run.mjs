import {evaluateJoint} from './assumption-canonical-joint-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=evaluateJoint();
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/joint';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
