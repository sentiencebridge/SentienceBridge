import {trainRobust,evaluateRobust} from './relational-robustness-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models,traces}=trainRobust(),{rows,oracle,...summary}=evaluateRobust(models);
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/relational-robustness';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,'training-branches':traces,summary,'evaluation-traces':rows,'oracle-diagnostic':oracle}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
