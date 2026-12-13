// V101: calibration and disagreement with independent synthetic observations.
// Uses actual V100 outputs; simulated failure arms are not learned reliability estimates.
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {revise} from './metacognitive-learning-v71.mjs';
const rows=JSON.parse(readFileSync(process.argv[2],'utf8'));
assert.equal(rows.length,120);
const scores={};const arms=['neural_memory','stale_memory','corrupted_memory','no_memory'];
const places=['grove','river','tower'];
function candidate(s){return places.findIndex(p=>s.endsWith('at the '+p+' .'));}
for(const arm of arms){
 let n=0,correct=0,abstained=0,wrongAccepted=0,duplicateParity=0,brier=0,naiveBrier=0;
 for(const row of rows){
  const v=candidate(row.answers[arm]);if(v<0){abstained++;continue;}
  n++;const truth=row.answers[arm]===row.expected;
  // The second report is derived from the first; must not increase confidence.
  const mem={id:'memory',group:'eden',report:true,accuracy:.9};
  const duplicate={...mem,id:'generation'};
  const single=revise(.5,[mem]);const correlated=revise(.5,[mem,duplicate]);
  assert.equal(single.p,correlated.p);duplicateParity++;
  const naive=revise(.5,[mem,{...duplicate,group:'wrong_independence'}]);
  brier+=(correlated.p-Number(truth))**2;naiveBrier+=(naive.p-Number(truth))**2;
  // Independently supplied fixture observation, not a learned or production witness.
  const witness={id:'independent',group:'witness',report:v===row.truth,accuracy:.9};
  const review=revise(.5,[mem,duplicate,witness]);
  if(review.p>=.85&&!review.conflicting){correct+=Number(truth);wrongAccepted+=Number(!truth);}
  else abstained++;
 }
 scores[arm]={total:rows.length,parsed:n,correct,wrongAccepted,abstained,duplicateParity,brier:n?brier/n:null,naiveBrier:n?naiveBrier/n:null};
 assert.equal(correct+wrongAccepted+abstained,rows.length);
}
assert.equal(scores.neural_memory.correct,120);
assert.equal(scores.corrupted_memory.wrongAccepted,0);
assert.equal(scores.stale_memory.wrongAccepted,0);
console.log(JSON.stringify({protocol:'integrated-v101-disagreement-calibration',scores,authority:false,caveat:'Fixture witness uses truth, not deployable independent perception. Brier reports illustrative confidence under distribution shift, not calibrated confidence.'}));
