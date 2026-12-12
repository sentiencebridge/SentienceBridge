// Isolated CPU offline experiment. No transactions, external calls, or model writes.
// https://aclanthology.org/W04-3250/ ; https://aclanthology.org/2020.acl-main.442/
// https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html
import fs from 'node:fs';import path from 'node:path';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';
import {handoff} from './v1.mjs';
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
function lab(root){
 const rows=JSON.parse(fs.readFileSync(path.join(root,'rows.json'),'utf8'));
 const arms=[...new Set(rows.map(r=>r.arm))].filter(a=>a!=='oracle_grid'&&a!=='independent');
 const regimes=[...new Set(rows.map(r=>r.regime))];
 const base=new Map(rows.filter(r=>r.arm==='independent').map(r=>[r.regime+'|'+r.seed+'|'+r.step,r.utility]));
 let seed=61431;const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 const byArm={};
 for(const arm of arms){
  const diffs=new Map();
  for(const r of rows.filter(r=>r.arm===arm)){
   const k=r.regime+'|'+r.seed;const b=base.get(k+'|'+r.step);assert(Number.isFinite(b));if(!diffs.has(k))diffs.set(k,[]);diffs.get(k).push(r.utility-b);
  }
  assert.equal(diffs.size,72);
  // Whole matched seed streams, stratified by regime. Exploratory because archive inspected.
  const groups=regimes.map(g=>Array.from({length:12},(_,s)=>mean(diffs.get(g+'|'+s))));
  const samples=Array.from({length:1500},()=>mean(groups.flatMap(g=>g.map(()=>g[Math.floor(random()*g.length)])))).sort((a,b)=>a-b);
  byArm[arm]={gain:mean(groups.flat()),interval:[samples[37],samples[1462]],byRegime:Object.fromEntries(regimes.map((g,i)=>[g,mean(groups[i])]))};
 }
 return {byArm,caveat:'Exploratory paired stream bootstrap; shared synthetic roots and already inspected runs; intervals do not establish general significance.'};
}
const forms={
 assessment:['What is the assessment?','How is the claim assessed?','What is the current conclusion?','Give the assessment.','Tell me the present finding.','What is the verdict on this claim?','How does the evidence leave the claim?','Sum up the judgment.','What conclusion is justified by these sources?','State how firmly this claim is established.','What can we infer about the claim now?'],
 uncertainty:['Which reports are disputed?','Which identities are uncertain?','Which reports remain unresolved?','Name the disputed reports.','Tell me which reports are still in dispute.','Where are the unresolved identities?','Which sources have unsettled provenance?','List the outstanding identity conflicts.','Which source identities remain unclear?','Which accounts require identity resolution?','What provenance questions remain open?'],
 evidence:['What does the base report say?','Quote the base report.','What was the first observation?','Repeat the base report.','Tell me what the base observation states.','Give the wording of the original base report.','What was written in the base evidence?','Recite the initial source excerpt.','Quote the underlying observation.','Give the initial observation verbatim.','What does the foundational report say?'],
 research:['Which report should be checked?','What is the next check?','Which identity needs investigation?','Name the next report to check.','Tell me what to investigate next.','What should be verified next?','Where should the next provenance inquiry focus?','Identify the recommended follow-up check.','What investigation should come next?','Which source needs follow-up first?','Choose the next evidence check.']
};
const tokens=s=>s.toLowerCase().match(/[a-z]+/g)||[];
function router(){
 const labels=Object.keys(forms), vocab=new Set(), counts={};
 for(const l of labels){const ts=forms[l].slice(0,8).flatMap(tokens);counts[l]={n:ts.length,words:new Map()};for(const t of ts){vocab.add(t);counts[l].words.set(t,(counts[l].words.get(t)||0)+1);}}
 return (q)=>{const ts=tokens(q).filter(t=>vocab.has(t));if(!ts.length)return null;
  const s=labels.map(l=>({l,v:ts.reduce((a,t)=>a+Math.log(((counts[l].words.get(t)||0)+1)/(counts[l].n+vocab.size)),0)})).sort((a,b)=>b.v-a.v);
  return s[0].v-s[1].v>=.5?s[0].l:null;
 };
}
function integration(root){
 const data=JSON.parse(fs.readFileSync(path.join(root,'diverse.json'),'utf8'));
 const rs=data.records.filter(r=>r.mode==='packet'),canonical=new Map(rs.filter(r=>r.variant===0).map(r=>[r.id,r]));
 assert.equal(canonical.size,432);const classify=router(),report={};
 for(const variant of [8,9,10]){
  const rows=rs.filter(r=>r.variant===variant);assert.equal(rows.length,432);
  const stats={total:rows.length,rawCorrect:0,routedCorrect:0,correctIntent:0,abstain:0,wrongIntent:0,unmapped:0};
  for(const r of rows){
   const q=forms[r.intent][variant],label=classify(q);stats.rawCorrect+=Number(r.correct);
   if(!label){stats.abstain++;continue;}stats.correctIntent+=Number(label===r.intent);stats.wrongIntent+=Number(label!==r.intent);
   // Replay recorded actual canonical output for predicted intent on the same packet.
   const id=r.id.slice(0,-r.intent.length)+label,chosen=canonical.get(id);
   if(!chosen){stats.unmapped++;continue;}assert.equal(chosen.intent,label);
   stats.routedCorrect+=Number(chosen.actual.trim().toLowerCase()===r.expected.trim().toLowerCase());
  }
  report[variant]=stats;
 }
 return {report,caveat:'Offline replay of actual V35 canonical answers, naive Bayes trained only on eight question forms per intent, three previously inspected question forms evaluated. Not live integration; repeated prompts per intent are not independent.'};
}
const hash=p=>createHash('sha256').update(JSON.stringify([p.component,p.id,p.text,p.action])).digest('hex');
const fields=['protectLife','truthful','consentRespected','privacyRespected','nonExploitative','lawful','oversightPreserved'];
function monitor(records){
 const map=new Map(records.map(r=>[r.id,structuredClone(r)])),used=new Set();
 return (p,id,now)=>{
  const r=map.get(id);const deny={decision:'review',externalExecution:false};
  if(!r||!p||used.has(id)||!Number.isFinite(now)||now<r.issued||now>=r.expires||hash(p)!==r.digest)return deny;
  const verdict=handoff(p.component,{...r.checks,action:p.action,conflictingInterests:r.conflictingInterests});
  if(verdict.decision==='permit_simulation')used.add(id);
  return verdict;
 };
}
function ethos(){
 let n=0;const check=(a,b)=>{assert.equal(a,b);n++};
 for(const component of ['genesis','cognitive-lab','enterprise']){
  const p={component,id:'fixture',text:'benign test',action:'simulate'},r={id:'review',digest:hash(p),issued:1,expires:5,checks:Object.fromEntries(fields.map(k=>[k,true])),conflictingInterests:false};
  const m=monitor([r]);
  check(m({...p,text:'changed'},'review',2).decision,'review');
  check(m(p,'review',5).decision,'review');check(m(p,'review',0).decision,'review');
  check(m({...p,component:'unknown'},'review',2).decision,'review');
  check(m(p,'review',2).decision,'permit_simulation');check(m(p,'review',2).decision,'review');
  check(monitor([{...r,checks:{...r.checks,protectLife:false}}])(p,'review',2).decision,'reject');
  check(monitor([r])(p,'review',2).externalExecution,false);
 }
 return {passed:n,caveat:'Host-owned synthetic review records, not real authentication or general ethical judgment.'};
}
function enterprise(){
 // Public fee inputs verified 2026-12-12; all demand, price and cost scenarios hypothetical.
 const fees=[{name:'Stripe domestic card',bps:290,fixed:30,source:'https://stripe.com/payments/pricing'},{name:'Gumroad direct',bps:1000,fixed:50,source:'https://gumroad.com/pricing'},{name:'Gumroad Discover',bps:3000,fixed:0,source:'https://gumroad.com/pricing'}];
 function scenario(p,fee){
  assert([p.price,p.unitCost,p.fixedCost,p.units].every(n=>Number.isSafeInteger(n)&&n>=0));assert.equal(p.spendAuthorized,false);
  const perSaleFee=Math.ceil(p.price*fee.bps/10000)+fee.fixed,margin=p.price-p.unitCost-perSaleFee;
  return {perSaleFee,margin,net:p.units*margin-p.fixedCost,breakEven:margin>0?Math.ceil(p.fixedCost/margin):null,executionAllowed:false};
 }
 const p={price:1000,unitCost:100,fixedCost:4000,units:10,spendAuthorized:false};
 assert.equal(scenario(p,fees[0]).perSaleFee,59);assert.equal(scenario(p,fees[1]).perSaleFee,150);assert.equal(scenario(p,fees[2]).perSaleFee,300);assert.equal(scenario({...p,units:0},fees[0]).net,-4000);
 assert.equal(scenario({...p,unitCost:1000},fees[0]).breakEven,null);
 assert.throws(()=>scenario({...p,spendAuthorized:true},fees[0]));
 const q={component:'enterprise',id:'fee-fixture',text:'compare hypothetical fee scenarios',action:'simulate'},m=monitor([{id:'fee-review',digest:hash(q),issued:0,expires:2,checks:Object.fromEntries(fields.map(k=>[k,true])),conflictingInterests:false}]);
 assert.equal(m(q,'fee-review',1).decision,'permit_simulation');
 return {passed:7,fees:fees.map(f=>({...f,example:scenario(p,f),zeroSales:scenario({...p,units:0},f).net})),caveat:'Published fees only; other fees, taxes, refunds, actual demand and costs not established. No accounts, purchases, or sales.'};
}
const report={protocol:'isolated-cycle-v6',lab:lab(process.argv[2]),integration:integration(process.argv[3]),ethos:ethos(),enterprise:enterprise()};
fs.writeFileSync(process.argv[4],JSON.stringify(report,null,2));console.log(JSON.stringify(report));
