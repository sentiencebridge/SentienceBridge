import {evaluateResolution} from './assumption-value-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {rows,oracles,...summary}=evaluateResolution();
console.log(JSON.stringify(summary));
const r=rows.find(x=>x.mode==='invariance'&&x.correct&&rows.some(y=>y.episode===x.episode&&y.seed===x.seed&&y.mode==='fixed-stop'&&!y.correct));
if(r)console.log(JSON.stringify({example:r}));
const dir=process.argv[2]||'/tmp/assumption-value';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({summary,rows,oracles}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
