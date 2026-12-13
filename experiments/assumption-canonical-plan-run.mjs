import {evaluateCanonicalPlan} from './assumption-canonical-plan-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=evaluateCanonicalPlan();
console.log(JSON.stringify(summary));
const example=rows.find(r=>r.mode==='three-step'&&r.trace.length===3&&r.correct&&rows.some(q=>q.episode===r.episode&&q.condition===r.condition&&q.mode==='two-step'&&!q.correct));
if(example)console.log(JSON.stringify({example}));
const dir=process.argv[2]||'/tmp/canonical-plan';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
