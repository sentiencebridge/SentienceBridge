import {trainUncertain,trainVerification,evaluateDependency} from './provenance-dependency-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models:base}=trainUncertain(),{model}=trainVerification(base),models={...base,verification:model};
const {rows,...summary}=evaluateDependency(models);
console.log(JSON.stringify(summary));
for(const condition of ['disputed-honest','disputed-shared-collusion','disputed-hidden-collusion']){
 const r=rows.find(x=>x.policy==='dependency-resolve'&&x.condition===condition&&x.resolutions);
 if(r)console.log(JSON.stringify({example:{episode:r.episode,condition:r.condition,seed:r.seed,ledger:r.ledger,assessment:r.view.assessment,actions:r.records.map(x=>x.selection)}}));
}
const dir=process.argv[2]||'/tmp/provenance-dependency';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,summary,'evaluation-traces':rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
