import {trainOutcome,evaluateOutcomes} from './assumption-outcome-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const model=trainOutcome(),{rows,oracles,calibrationRows,...summary}=evaluateOutcomes(model);
console.log(JSON.stringify(summary));
for(const r of [rows.find(x=>x.mode==='learned'&&x.correct&&rows.some(y=>y.episode===x.episode&&y.mode==='uniform'&&!y.correct)),rows.find(x=>x.mode==='learned'&&!x.correct&&rows.some(y=>y.episode===x.episode&&y.mode==='uniform'&&y.correct))]){
 if(r)console.log(JSON.stringify({example:r}));
}
const dir=process.argv[2]||'/tmp/assumption-outcome';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({model,summary,rows,oracles,calibrationRows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
