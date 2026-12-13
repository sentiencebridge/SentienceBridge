import {trainUncertain,trainVerification,evaluateVerification} from './verification-value-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models:base}=trainUncertain(),{model,traces}=trainVerification(base),models={...base,verification:model};
const {rows,oracle,...summary}=evaluateVerification(models);
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/verification-value';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,'training-traces':traces,summary,'evaluation-traces':rows,'oracle-diagnostic':oracle}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
