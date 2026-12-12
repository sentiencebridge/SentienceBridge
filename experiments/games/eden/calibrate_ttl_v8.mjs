// Use pooled calibration, never the test world's condition label.
import fs from 'node:fs';import assert from 'node:assert/strict';
const {calibrateRules}=await import(process.argv[3]);
const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const rows=Object.values(data).flatMap(x=>x.calibration);
// Seeds are reused across conditions in V7; select one condition per seed, not two correlated probes.
const bySeed=new Map();for(const [condition,{calibration}] of Object.entries(data))for(const r of calibration)if((r.world%2===0)===(condition==='stationary'))bySeed.set(r.world,r);
const probes=[...bySeed.values()];assert.ok(probes.length>=200);
const ages=[120,36,24,12,6,4,2],rules=ages.map(age=>x=>x.age<=age);
const k=calibrateRules(probes,rules,{risk:.15,alpha:.05,min:30});
const config={version:1,ttl:k===null?0:ages[k],abstained:k===null,calibration:probes.length};
fs.writeFileSync(process.argv[4],JSON.stringify(config));console.log(JSON.stringify({protocol:'eden-calibration-v8',...config,authority:false,caveat:'Pooled balanced stationary/changing probes; one per seed; offline labels, not condition-specific guarantees.'}));
