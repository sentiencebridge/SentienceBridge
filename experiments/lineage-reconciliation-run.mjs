import {trainUncertain,evaluateReconciliation} from './lineage-reconciliation-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models,traces}=trainUncertain(),{rows,...summary}=evaluateReconciliation(models);
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/lineage-reconciliation';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,'training-branches':traces,summary,'evaluation-traces':rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
