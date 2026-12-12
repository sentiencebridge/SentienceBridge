import {trainUncertain,trainVerification,evaluateConditional} from './provenance-conditional-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models:base}=trainUncertain(),{model}=trainVerification(base),models={...base,verification:model};
const {rows,...summary}=evaluateConditional(models);
console.log(JSON.stringify(summary));
for(const reason of ['invariant-across-conditional-origins','assessment-depends-on-unverified-origin']){
 const r=rows.find(x=>x.policy==='consensus'&&x.view.reason===reason);
 if(r)console.log(JSON.stringify({example:{episode:r.episode,seed:r.seed,condition:r.condition,view:r.view,ledger:r.ledger,actions:r.records.map(x=>x.selection)}}));
}
const dir=process.argv[2]||'/tmp/provenance-conditional';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,summary,'evaluation-traces':rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
