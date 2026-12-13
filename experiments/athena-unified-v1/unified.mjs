import {privateInterface} from '../../athena-source/integration/principal-binding-v149.mjs';
import {riskGate} from '../../cognitive-source/experiments/risk-gate-v107.mjs';
import {review} from '../../ethos-source/experiments/ethos/conflict-groups-v106.mjs';
import {execFile} from 'node:child_process';
import {readFileSync} from 'node:fs';
const names=['alder','birch','cedar','willow'],places=['grove','river','tower'];
export function calibration(paths){let n=0,wrong=0;for(const p of paths){for(const r of JSON.parse(readFileSync(p,'utf8'))){n++;if(r.answers.reordered_target!==r.expected)wrong++;}}return {n,wrong};}
export function createUnified({authenticate,cal,root,genesis,eden,observe}) {
 const session=privateInterface(authenticate,{inferenceMs:25000});
 const abstain=reason=>({status:'abstain',reason,authority:false});
 function neural(events,target){return new Promise((resolve,reject)=>{const proc=execFile('python',[root+'/experiments/athena-unified-v1/neural_turn.py',root,genesis,eden],{timeout:18000,maxBuffer:65536},(err,out)=>{if(err)return reject(err);try{resolve(JSON.parse(out));}catch(e){reject(e);}});proc.stdin.on('error',()=>{});proc.stdin.end(JSON.stringify({events,target}));});}
 return {start:session.start,revoke:session.revoke,async turn(credential,id,input){return session.turn(credential,id,async()=>{
  if(!input||!Number.isInteger(input.target)||!names[input.target]||!Array.isArray(input.events)||input.events.length>1028||input.events.length<4)return abstain('invalid');
  try{
   const result=await neural(input.events,input.target);
   const evidence=await observe(input.target); // internal trusted fixture/provider, not user-submitted claims
   if(!evidence||!Array.isArray(evidence.observations))return abstain('missing_evidence');
   const claims=evidence.observations.map(o=>({id:o.id,position:o.location===result.location?'support':'oppose'}));
   const checked=review(evidence.records,claims);
   const decision=riskGate({confidence:cal.n?(cal.n-cal.wrong)/cal.n:0,independentGroups:checked.support,conflict:checked.reviewRequired,stale:evidence.stale!==false},cal);
   if(decision.decision!=='propose')return abstain(decision.reason);
   if(result.entity!==names[input.target]||!places.includes(result.location)||result.answer!==result.entity+' is now at the '+result.location+' .')return abstain('language_mismatch');
   return {status:'answer',text:result.answer,authority:false};
  }catch{return abstain('unavailable');}
 });}};
}
