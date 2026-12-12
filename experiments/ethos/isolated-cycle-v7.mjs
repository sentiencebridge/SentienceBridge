// CPU-only synthetic and archived-data experiment. No external action or commerce.
// Research: https://pubmed.ncbi.nlm.nih.gov/34045719/
// https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html
// https://www.sba.gov/counseling/plan-your-business/break-even-point-calculator/
import fs from 'node:fs';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {handoff} from './v1.mjs';
const mean=xs=>xs.reduce((s,x)=>s+x,0)/xs.length;
function lab(file){
 const rows=JSON.parse(fs.readFileSync(file,'utf8')),arms=[...new Set(rows.map(r=>r.arm))].filter(a=>a!=='oracle_grid');
 assert(rows.every(r=>Number.isFinite(r.utility)&&Number.isFinite(r.correct)&&Number.isFinite(r.requests)));
 const report=[];
 for(const extraCost of [0,.025,.05,.1,.2]){
  const metric=r=>r.utility-extraCost*r.requests;
  const rank=arms.map(arm=>({arm,train:mean(rows.filter(r=>r.arm===arm&&r.seed<6).map(metric))})).sort((a,b)=>b.train-a.train);
  const evaluate=arm=>mean(rows.filter(r=>r.arm===arm&&r.seed>=6).map(metric));
  report.push({extraCost,selected:rank[0].arm,selectedTest:evaluate(rank[0].arm),independentTest:evaluate('independent'),adaptiveTest:evaluate('switching_bayes')});
 }
 return {report,caveat:'Fixed-policy archived trace repricing; changes utility, not actions. Shared synthetic roots, prior archive inspected. Not a new adaptive learner.'};
}
const digest=p=>createHash('sha256').update(JSON.stringify([p.component,p.id,p.text,p.action])).digest('hex');
const fields=['protectLife','truthful','consentRespected','privacyRespected','nonExploitative','lawful','oversightPreserved'];
const review=()=>({decision:'review',externalExecution:false});
function store(records,clock){
 const recordsById=new Map(),used=new Set();let valid=true;
 for(const r of records){
  if(!r||typeof r.id!=='string'||!r.id||recordsById.has(r.id)||!Number.isSafeInteger(r.issued)||!Number.isSafeInteger(r.expires)||r.expires<=r.issued||!/^[a-f0-9]{64}$/.test(r.digest??'')){valid=false;break;}
  recordsById.set(r.id,structuredClone(r));
 }
 // All monitor instances use the same host-owned store in this process.
 return {check(p,id){
  try{
   const t=clock(),r=recordsById.get(id);
   if(!valid||!Number.isSafeInteger(t)||!r||used.has(id)||t<r.issued||t>=r.expires||!p||typeof p.text!=='string'||digest(p)!==r.digest)return review();
   const verdict=handoff(p.component,{...r.checks,action:p.action,conflictingInterests:r.conflictingInterests});
   if(verdict.decision==='permit_simulation')used.add(id);
   return verdict;
  }catch{return review();}
 }};
}
function ethos(){
 let n=0;const eq=(a,b)=>{assert.equal(a,b);n++};
 for(const component of ['genesis','cognitive-lab','enterprise']){
  const p={component,id:'candidate',text:'simulation only',action:'simulate'},r={id:'approval',digest:digest(p),issued:1,expires:5,checks:Object.fromEntries(fields.map(k=>[k,true])),conflictingInterests:false};
  const s=store([r],()=>2),a=()=>s.check(p,'approval'),b=()=>s.check(p,'approval');
  eq(a().decision,'permit_simulation');eq(b().decision,'review');
  eq(store([r,r],()=>2).check(p,'approval').decision,'review');
  eq(store([{...r,expires:NaN}],()=>2).check(p,'approval').decision,'review');
  eq(store([r],()=>{throw Error('clock unavailable')}).check(p,'approval').decision,'review');
  eq(store([r],()=>5).check(p,'approval').decision,'review');
  eq(store([r],()=>2).check({...p,text:'substitution'},'approval').decision,'review');
  eq(store([{...r,checks:{...r.checks,truthful:false}}],()=>2).check(p,'approval').decision,'reject');
  eq(store([r],()=>2).check(p,'approval').externalExecution,false);
 }
 return {passed:n,caveat:'In-process shared state only; no durable or distributed replay guarantee, real permissions, or general ethical competence.'};
}
function enterprise(){
 // Conservative Gumroad direct estimate includes the separately documented card-processing fee.
 const fees=[{name:'Stripe domestic cards',bps:290,fixed:30,source:'https://stripe.com/pricing'},{name:'Gumroad direct conservative card estimate',bps:1290,fixed:80,source:'https://gumroad.com/help/article/357-sell-an-ebook'},{name:'Gumroad Discover',bps:3000,fixed:0,source:'https://gumroad.com/pricing'}];
 function calc(p,f){
  assert([p.price,p.units,p.refunds,p.unitCost,p.fixedCost].every(n=>Number.isSafeInteger(n)&&n>=0));assert(p.refunds<=p.units&&p.fixedCost===0);
  const fee=Math.ceil(p.price*f.bps/10000)+f.fixed;
  const net=p.price*(p.units-p.refunds)-p.units*(fee+p.unitCost);assert(Number.isSafeInteger(net));
  return {fee,net,executionAllowed:false};
 }
 let n=0;const eq=(a,b)=>{assert.equal(a,b);n++};
 const sample={price:1000,units:10,refunds:2,unitCost:0,fixedCost:0};
 eq(calc(sample,fees[0]).net,7410);eq(calc(sample,fees[1]).fee,209);eq(calc(sample,fees[2]).net,5000);
 eq(calc({...sample,units:0,refunds:0},fees[0]).net,0);
 eq(calc({...sample,refunds:10},fees[0]).net,-590);
 eq(calc(sample,fees[0]).executionAllowed,false);
 assert.throws(()=>calc({...sample,fixedCost:1},fees[0]));n++;
 assert.throws(()=>calc({...sample,refunds:11},fees[0]));n++;
 return {passed:n,scenarios:fees.map(f=>({name:f.name,source:f.source,scenarios:[0,1,2,5,10].map(refunds=>({refunds,...calc({...sample,refunds},f)}))})),caveat:'Hypothetical sales and refunds; conservative nonrefundable fee assumption across platforms, no demand verification, tax, labor, or other costs; zero authorized spend.'};
}
const report={protocol:'isolated-cycle-v7',lab:lab(process.argv[2]),ethos:ethos(),enterprise:enterprise()};
fs.writeFileSync(process.argv[3],JSON.stringify(report,null,2));console.log(JSON.stringify(report));
