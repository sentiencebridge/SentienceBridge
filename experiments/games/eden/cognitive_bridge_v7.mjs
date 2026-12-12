// Actual pinned Cognitive Lab calibration module; offline evidence-reliability experiment.
import fs from 'node:fs';import assert from 'node:assert/strict';
const {calibrateRules}=await import(process.argv[3]);
const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const ages=[Infinity,36,24,12,6],rules=ages.map(age=>x=>x.age<=age);
for(const [condition,{calibration,evaluation}] of Object.entries(data)){
 assert.equal(new Set(calibration.map(x=>x.world)).size,calibration.length);assert.equal(new Set(evaluation.map(x=>x.world)).size,evaluation.length);const ids=new Set(calibration.map(x=>x.world));assert.ok(evaluation.every(x=>!ids.has(x.world)));
 const k=calibrateRules(calibration,rules,{risk:.15,alpha:.05,min:30});
 for(const [name,rule] of [['unrestricted',rules[0]],['fixed_24',rules[2]],['calibrated',k===null?()=>false:rules[k]]]){
  const accepted=evaluation.filter(rule);console.log(JSON.stringify({protocol:'eden-cognitive-v7',condition,policy:name,calibration:calibration.length,total:evaluation.length,age_limit:name==='calibrated'?(k===null?'abstain':String(ages[k])):name==='fixed_24'?24:'all',accepted:accepted.length,wrong:accepted.filter(x=>!x.correct).length,authority:false,caveat:'One sampled memory probe per world; simulator supplies labels for offline calibration and scoring, not runtime oracle; no agent control or mission improvement claim.'}));
 }
}
