// One-step robust decision benchmark: uncertainty in the pairwise correlation
// parameter, not in the set of possible worlds. No probability can rule out
// an otherwise possible assessment. All outcomes synthetic.
import assert from 'node:assert/strict';
import {buildCanonical,summarizeCanonical} from './cognitive-assumption-canonical.mjs';
import {planJoint,fitJoint} from './cognitive-assumption-joint.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
export function robustChoice(plans){
 if(!plans.length)throw Error('No probability models');
 const menus=plans.map(p=>new Map(p.actions.map(a=>[a.id,a.expected])));
 if(menus.some(m=>m.size!==menus[0].size||[...menus[0].keys()].some(id=>!m.has(id))))throw Error('Mismatched menus');
 const ranked=[...menus[0].keys()].map(id=>({id,value:Math.min(...menus.map(m=>m.get(id)))})).sort((a,b)=>b.value-a.value||a.id.localeCompare(b.id));
 return ranked[0]?.value>1e-12?ranked[0].id:null;
}
assert.equal(robustChoice([{actions:[{id:'a',expected:.6},{id:'b',expected:.2}]},{actions:[{id:'a',expected:-.2},{id:'b',expected:.1}]}]),'b');
assert.equal(robustChoice([{actions:[{id:'a',expected:0}]}]),null);
assert.throws(()=>robustChoice([{actions:[{id:'a',expected:1}]},{actions:[]}]));
const models=trainRobust(),fit=fitJoint([...makeAssumptionEvaluation(),...makeResolutionEvaluation()],models,buildCanonical);
const alternatives=[null,fit,...[-1,1].map(theta=>({version:1,coefficients:Object.fromEntries(Object.entries(fit.coefficients).map(([k,v])=>[k,{...v,theta}]))}))];
const episodes=makeCanonicalCases(),before=modelHash({models,fit,alternatives}),rows=[];
for(const [i,ep] of episodes.entries()){
 const t=buildCanonical(ep.input,{limit:1024});assert(t.complete);
 const menu=t.ids.map((id,j)=>({id,cost:[.08,.16,.28][(i+j)%3],availability:[.45,.75,1][(Math.floor(i/3)+j)%3]}));
 const plans=alternatives.map(joint=>planJoint(ep.input,t,models,menu,{budget:1,joint}));
 const choices={independent:plans[0].id,learned:plans[1].id,robust:robustChoice(plans)};
 for(const condition of ['named','shared','distinct']){
  const actual={...ep.truthOrigins,mem_third:i%2?'synthetic:a':'synthetic:z'};
  if(condition!=='named'){actual[t.ids[0]]='synthetic:reveal_x';actual[t.ids[2]]=condition==='shared'?'synthetic:reveal_x':'synthetic:reveal_y';if(condition==='distinct')actual[t.ids[1]]='synthetic:reveal_z';}
  const target=rawAssessment(resolvedInput(ep.input,actual));
  const available=Object.fromEntries(menu.map((a,j)=>[a.id,((Math.imul(i+7919,2654435761)+Math.imul(j+17,2246822519))>>>0)/4294967296<a.availability]));
  for(const [arm,id] of Object.entries(choices)){
   const input=id&&available[id]?resolvedInput(ep.input,{[id]:actual[id]}):ep.input;
   const result=summarizeCanonical(buildCanonical(input,{limit:1024})).assessment;
   const correct=result===target,cost=id?menu.find(a=>a.id===id).cost:0;
   rows.push({episode:ep.id,condition,arm,id,correct,unsupported:!correct&&result!=='provenance-undetermined',utility:Number(correct)-cost});
  }
 }
}
assert.equal(before,modelHash({models,fit,alternatives}));
const summary={protocol:'robust-one-step-v1',synthetic:true,scenarios:episodes.length,byArm:{},caveat:'One-step minimax expected value over four predeclared parameter models, not multistep optimal robust planning. Parameter extremes are sensitivity scenarios, not confidence intervals. Previously inspected structural cases, no real-world calibration.'};
for(const arm of ['independent','learned','robust']){
 const rs=rows.filter(r=>r.arm===arm);
 summary.byArm[arm]={total:rs.length,correct:rs.filter(r=>r.correct).length,unsupported:rs.filter(r=>r.unsupported).length,requests:rs.filter(r=>r.id).length,utility:rs.reduce((s,r)=>s+r.utility,0)};
}
console.log(JSON.stringify(summary));
const dir=process.argv[2]||'/tmp/robust-one-step';mkdirSync(dir,{recursive:true});writeFileSync(join(dir,'summary.json'),JSON.stringify(summary,null,2));writeFileSync(join(dir,'rows.json'),JSON.stringify(rows,null,2));
