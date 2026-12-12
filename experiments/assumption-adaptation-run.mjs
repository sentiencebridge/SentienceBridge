import {evaluateAdaptation} from './assumption-adaptation-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,probabilities,...summary}=evaluateAdaptation();
console.log(JSON.stringify(summary));
const example=rows.find(r=>r.mode==='recent'&&r.condition==='reversed'&&r.trace.length&&rows.some(q=>q.mode==='frozen'&&q.clock===r.clock&&r.utility>q.utility+1e-9));
if(example)console.log(JSON.stringify({example}));
const dir=process.argv[2]||'/tmp/adaptation';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows,probabilities}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
