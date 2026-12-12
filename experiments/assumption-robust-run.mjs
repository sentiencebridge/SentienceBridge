import {trainRobust,evaluateRobust} from './assumption-robust-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const models=trainRobust(),{rows,oracles,calibrationRows,...summary}=evaluateRobust(models);
console.log(JSON.stringify(summary));
for(const r of [rows.find(x=>x.mode==='robust'&&x.correct&&rows.some(y=>y.episode===x.episode&&y.condition===x.condition&&y.mode==='learned'&&!y.correct)),rows.find(x=>x.mode==='robust-cost'&&x.decision.reason==='expected-value-below-cost')]){
 if(r)console.log(JSON.stringify({example:r}));
}
const dir=process.argv[2]||'/tmp/assumption-robust';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,summary,rows,oracles,calibrationRows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
