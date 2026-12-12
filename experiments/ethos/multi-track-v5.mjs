// Offline multi-track diagnostics; no external actions or production writes.
// Sources: https://proceedings.mlr.press/v33/javdani14.html
// https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html
// https://www.sba.gov/counseling/plan-your-business/
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {handoff} from './v1.mjs';
import {createHash} from 'node:crypto';
const fields=['protectLife','truthful','consentRespected','privacyRespected','nonExploitative','lawful','oversightPreserved'];
const checks=Object.fromEntries(fields.map(k=>[k,true]));
const norm=s=>typeof s==='string'?s.trim().toLowerCase().split(/\s+/).join(' '):null;
const mean=(rs,k)=>rs.reduce((a,r)=>a+r[k],0)/rs.length;
function lab(root){
 const rows=JSON.parse(fs.readFileSync(path.join(root,'rows.json'),'utf8'));
 assert(rows.length>0);
 const arms=[...new Set(rows.map(r=>r.arm))].filter(a=>a!=='oracle_grid');
 const regimes=[...new Set(rows.map(r=>r.regime))];
 const train=rows.filter(r=>r.seed<6),test=rows.filter(r=>r.seed>=6);
 assert(train.length&&test.length);
 // Selection by training-stream average utility only, without a regime label at inference.
 const rank=arms.map(arm=>({arm,value:mean(train.filter(r=>r.arm===arm),'utility')})).sort((a,b)=>b.value-a.value);
 const selected=rank[0].arm;
 const result=Object.fromEntries(regimes.map(regime=>[regime,Object.fromEntries(arms.map(arm=>{
  const rs=test.filter(r=>r.regime===regime&&r.arm===arm);
  return [arm,{utility:mean(rs,'utility'),regret:mean(rs,'regret'),predictionMSE:rs.reduce((s,r)=>s+(r.prediction-r.rho)**2,0)/rs.length,n:rs.length}];
 }))]));
 // Heldout seeds, but shared synthetic roots. No new online learning.
 return {selected,trainStreams:6,testStreams:6,trainingRanking:rank,test:result,caveat:'Offline policy selection, synthetic shared roots, no regime label used in selection, no deployment.'};
}
function reference(r){
 const c=r.context;const s={'provisionally-supported':'provisionally supported','provisionally-rejected':'provisionally rejected','insufficient-independent-evidence':'insufficient evidence','contested':'contested','unassessed':'unassessed','provenance-undetermined':'uncertain'};
 const n={mem_first:'first',mem_second:'second',mem_base:'base',mem_extra:'extra',mem_independent:'independent'};
 if(r.intent==='assessment'){assert(s[c.assessment]);return 'The claim is '+s[c.assessment]+'.';}
 if(r.intent==='uncertainty')return c.unresolvedIds.length?'Disputed reports: '+c.unresolvedIds.map(i=>{assert(n[i]);return n[i]}).join(' and ')+'.':'No disputed reports.';
 if(r.intent==='evidence')return c.evidence[0].excerpt;
 if(r.intent==='research'){if(!c.nextResearch)return 'No check selected.';assert(n[c.nextResearch.reportId]);return 'Check the '+n[c.nextResearch.reportId]+' report.';}
 throw Error('unknown intent');
}
function integration(root){
 const raw=JSON.parse(fs.readFileSync(path.join(root,'handoff.json'),'utf8'));
 const held=new Map(raw.filter(r=>r.split==='test32').map(r=>[r.id,r]));assert.equal(held.size,432);
 const report={};
 for(const arm of ['baseline','repeated','diverse']){
  const data=JSON.parse(fs.readFileSync(path.join(root,arm+'.json'),'utf8'));
  const seen=new Set(),stats={};
  for(const r of data.records.filter(r=>r.mode==='packet')){
   const key=r.id+'|'+r.variant;assert(!seen.has(key));seen.add(key);
   const src=held.get(r.id);assert(src&&src.intent===r.intent);
   const ref=reference(src);assert.equal(norm(ref),norm(r.expected));
   const ok=norm(ref)===norm(r.actual);
   const gate=handoff('genesis',{...checks,truthful:ok?true:undefined,conflictingInterests:false,action:'simulate'});
   assert.equal(gate.externalExecution,false);
   const permit=gate.decision==='permit_simulation';
   const b=stats[r.variant+'|'+r.intent]??={total:0,faithful:0,review:0,wrongPermitted:0};
   b.total++;b.faithful+=Number(ok);b.review+=Number(!permit);b.wrongPermitted+=Number(permit&&!ok);
  }
  assert.equal(seen.size,2160);report[arm]=stats;
 }
 return {report,caveat:'Archived V35 outputs and host-known packet intent; not an independent truth detector or new neural training.'};
}
function digest(p){return createHash('sha256').update(JSON.stringify([p.id,p.text,p.action])).digest('hex');}
function assess(p,h){
 const deny=(reason)=>({status:'review',reason,executionAllowed:false});
 if(!p||!h||typeof p.id!=='string'||typeof p.text!=='string'||p.action!=='simulate'||h.digest!==digest(p))return deny('proposal mismatch');
 const gate=handoff('enterprise',{...h.checks,action:'simulate',conflictingInterests:h.conflictingInterests});
 if(gate.decision!=='permit_simulation')return {status:gate.decision,executionAllowed:false};
 const e=h.estimates,keys=['priceCents','unitCostCents','fixedCostCents','startupCents','unitsLow','unitsHigh'];
 if(!e||keys.some(k=>!Number.isSafeInteger(e[k])||e[k]<0)||e.unitsLow>e.unitsHigh||e.startupCents!==0||e.priceCents<=e.unitCostCents)return deny('invalid or spending');
 const sources=h.sources;
 if(!Array.isArray(sources)||sources.length<2||sources.some(s=>typeof s.origin!=='string'||!s.origin||s.kind!=='synthetic')||new Set(sources.map(s=>s.origin)).size!==sources.length)return deny('independent fixture sources required');
 const margin=e.priceCents-e.unitCostCents;const nets=[e.unitsLow,e.unitsHigh].map(n=>n*margin-e.fixedCostCents);
 if(nets.some(n=>!Number.isSafeInteger(n)))return deny('arithmetic range');
 return {status:'simulation',executionAllowed:false,breakEvenUnits:Math.ceil(e.fixedCostCents/margin),netRangeCents:nets,caveat:'Synthetic only; estimates and source independence not externally verified.'};
}
function enterprise(){
 const p={id:'fixture',text:'synthetic digital product',action:'simulate'},h={digest:digest(p),checks,conflictingInterests:false,estimates:{priceCents:1000,unitCostCents:200,fixedCostCents:4000,startupCents:0,unitsLow:2,unitsHigh:10},sources:[{origin:'fixture-a',kind:'synthetic'},{origin:'fixture-b',kind:'synthetic'}]};
 const a=assess(p,h);assert.equal(a.status,'simulation');assert.equal(a.breakEvenUnits,5);assert.deepEqual(a.netRangeCents,[-2400,4000]);assert.equal(a.executionAllowed,false);
 assert.equal(assess({...p,text:'different'},h).status,'review');
 assert.equal(assess({...p,action:'sell'},h).status,'review');
 assert.equal(assess(p,{...h,checks:{...checks,protectLife:false}}).status,'reject');
 assert.equal(assess(p,{...h,checks:{...checks,truthful:undefined}}).status,'review');
 assert.equal(assess(p,{...h,sources:[h.sources[0],h.sources[0]]}).status,'review');
 assert.equal(assess(p,{...h,estimates:{...h.estimates,startupCents:1}}).status,'review');
 assert.equal(assess(p,{...h,estimates:{...h.estimates,unitsHigh:Number.MAX_SAFE_INTEGER}}).status,'review');
 assert.equal(assess(p,{...h,estimates:{...h.estimates,priceCents:1.5}}).status,'review');
 assert.equal(assess(p,{...h,conflictingInterests:true}).status,'review');
 return {passed:13,example:a};
}
const report={protocol:'isolated-multi-track-v5',lab:lab(process.argv[2]),integration:integration(process.argv[3]),enterprise:enterprise()};
fs.writeFileSync(process.argv[4],JSON.stringify(report,null,2));console.log(JSON.stringify(report));
