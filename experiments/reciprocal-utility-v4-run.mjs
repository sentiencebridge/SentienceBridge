import {cases,publicRows,evaluateReciprocal,trial} from './reciprocal-proposals.mjs';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import {join} from 'node:path';
const [mode,dir]=process.argv.slice(2);
if(!dir||!['export','evaluate'].includes(mode))throw Error('Invalid arguments');
mkdirSync(dir,{recursive:true});
const cs=cases();
// Split entire episodes, never individual stages. Gate calibration cannot use training rows.
const train=cs.filter(c=>c.split==='calibration'&&Number(c.id.split('_')[1])%4!==0);
const evalCases=cs.filter(c=>!train.includes(c));
const actions=[null,'mem_first','mem_second'];
if(mode==='export'){
 const labels=train.map(c=>({id:c.id,utilities:actions.map(id=>id===null||c.packet.unresolvedIds.includes(id)?trial(c,id).utility:-1)}));
 const prompts=publicRows(cs).map((p,i)=>({...p,context:{...p.context,observations:cs[i].packet.evidence.map(e=>({id:e.id,status:e.identityStatus,verifiedOrigin:e.verifiedOrigin})),attestations:cs[i].input.ledger.records.map(r=>({id:r.reportId,witnessOrigins:r.witnesses.filter(w=>cs[i].input.trustedWitnesses.includes(w.id)).map(w=>w.origin)}))}}));
 for(const p of prompts){if(Object.keys(p.context).sort().join(',')!=='attestations,claim,evidence,observations')throw Error('Projection leak');}
 writeFileSync(join(dir,'prompts.json'),JSON.stringify(prompts));
 writeFileSync(join(dir,'train.json'),JSON.stringify(labels));
 const groups=new Map();
 for(const row of labels){
  const p=prompts.find(x=>x.id===row.id);
  const key=JSON.stringify(p.context);
  const a=groups.get(key)||[];a.push(row.utilities);groups.set(key,a);
 }
 const ambiguous=[...groups.values()].filter(xs=>new Set(xs.map(x=>JSON.stringify(x))).size>1).length;
 console.log(JSON.stringify({phase:'export',train:train.length,gate:evalCases.filter(c=>c.split==='calibration').length,test:evalCases.filter(c=>c.split==='test').length,ambiguousPublicContexts:ambiguous}));
}else{
 for(const arm of ['sequence','utility','stop']){
  const records=JSON.parse(readFileSync(join(dir,arm+'.json'),'utf8'));
  if(records.length!==evalCases.length||new Set(records.map(r=>r.id)).size!==evalCases.length)throw Error('Invalid output coverage');
  const {rows,...summary}=evaluateReciprocal(evalCases,Object.fromEntries(records.map(r=>[r.id,r.actual])));
  summary.protocol='reciprocal-utility-v4';summary.arm=arm;summary.trainRows=train.length;
  summary.caveat='Frozen Genesis backbone, bounded observable eligibility mask, sequence-score vs supervised utility head vs stop. Action text is rendered from selected ID, not free neural generation. Reused V3 synthetic split; no recommendation or test truth enters the model.';
  console.log(JSON.stringify(summary));
  console.log(JSON.stringify({arm,examples:rows.filter(r=>r.mode==='gated').slice(0,8)}));
  writeFileSync(join(dir,arm+'_summary.json'),JSON.stringify(summary,null,2));
  writeFileSync(join(dir,arm+'_trials.json'),JSON.stringify(rows,null,2));
 }
}
