import {trainUncertain,trainVerification,evaluateQuorum} from './provenance-quorum-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models:base}=trainUncertain(),{model}=trainVerification(base),models={...base,verification:model};
const {rows,...summary}=evaluateQuorum(models);
console.log(JSON.stringify(summary));
for(const r of [rows.find(x=>x.policy==='sensitive-resolve'&&x.quorumCorrections),rows.find(x=>x.policy==='sensitive-resolve'&&x.falseQuorum)]){
 if(r)console.log(JSON.stringify({example:{episode:r.episode,seed:r.seed,condition:r.condition,ledger:r.ledger,assessment:r.view.assessment,actions:r.records.map(x=>x.selection)}}));
}
const dir=process.argv[2]||'/tmp/provenance-quorum';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,summary,'evaluation-traces':rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
