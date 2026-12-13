import {trainUncertain,trainVerification,evaluateHypothesis} from './provenance-hypothesis-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models:base}=trainUncertain(),{model}=trainVerification(base),models={...base,verification:model};
const {rows,...summary}=evaluateHypothesis(models);
console.log(JSON.stringify(summary));
for(const r of [rows.find(x=>x.policy==='hypothesis-plan'&&x.hypothesisSteps),rows.find(x=>x.policy==='hypothesis-plan'&&x.falseHypotheses)]){
 if(r)console.log(JSON.stringify({example:{episode:r.episode,condition:r.condition,seed:r.seed,ledger:r.ledger,assessment:r.view.assessment,actions:r.records.map(x=>({selection:x.selection,planning:x.planning}))}}));
}
const dir=process.argv[2]||'/tmp/provenance-hypothesis';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,summary,'evaluation-traces':rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
