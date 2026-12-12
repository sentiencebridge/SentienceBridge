import {evaluatePlanning} from './assumption-lookahead-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,...summary}=evaluatePlanning();
console.log(JSON.stringify(summary));
const example=rows.find(r=>r.mode==='lookahead'&&r.trace.length===2&&r.correct&&rows.some(q=>q.mode==='myopic'&&q.episode===r.episode&&q.condition===r.condition&&!q.correct));
if(example)console.log(JSON.stringify({example}));
const dir=process.argv[2]||'/tmp/lookahead';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
