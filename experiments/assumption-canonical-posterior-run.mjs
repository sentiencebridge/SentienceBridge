import {evaluatePosterior} from './assumption-canonical-posterior-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=evaluatePosterior();
console.log(JSON.stringify(summary));
const example=rows.find(r=>r.mode==='posterior'&&rows.some(q=>q.mode==='recompute'&&q.episode===r.episode&&q.condition===r.condition&&r.utility>q.utility+1e-9));
if(example)console.log(JSON.stringify({example}));
const dir=process.argv[2]||'/tmp/posterior';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
