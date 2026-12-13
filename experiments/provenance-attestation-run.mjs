import {trainUncertain,evaluateAttestations} from './provenance-attestation-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const {models}=trainUncertain(),{rows,...summary}=evaluateAttestations(models);
console.log(JSON.stringify(summary));
const example=rows.find(r=>r.policy==='risk-check'&&r.corrected&&r.finalCorrect&&!rows.find(x=>x.policy==='no-check'&&x.episode===r.episode&&x.seed===r.seed&&x.condition===r.condition).finalCorrect)||rows.find(r=>r.policy==='risk-check'&&r.corrected);
if(example)console.log(JSON.stringify({example:{episode:example.episode,condition:example.condition,seed:example.seed,records:example.records.map(r=>({request:r.request,selection:r.selection,assessment:r.assessment,attestation:r.attestation,checkFeatures:r.checkFeatures}))}}));
const dir=process.argv[2]||'/tmp/provenance-attestation';mkdirSync(dir,{recursive:true});
for(const [name,value] of Object.entries({models,summary,'evaluation-traces':rows}))writeFileSync(join(dir,name+'.json'),JSON.stringify(value,null,2));
