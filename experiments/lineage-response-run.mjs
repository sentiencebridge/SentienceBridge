import {trainUncertain,trainResponses,evaluateResponses} from './lineage-response-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models:base}=trainUncertain(),{model,traces,opportunities}=trainResponses(base),models={...base,response:model};
const {rows,...summary}=evaluateResponses(models);
console.log(JSON.stringify({...summary,trainingOpportunities:opportunities}));
const dir=process.argv[2]||'/tmp/lineage-response';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,'response-training-traces':traces,summary,'evaluation-traces':rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
