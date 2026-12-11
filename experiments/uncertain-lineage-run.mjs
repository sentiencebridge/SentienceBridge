import {trainUncertain,evaluateUncertain} from './uncertain-lineage-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models,traces}=trainUncertain(),{rows,oracle,...summary}=evaluateUncertain(models);
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/uncertain-lineage';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,'training-branches':traces,summary,'evaluation-traces':rows,'oracle-diagnostic':oracle}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
