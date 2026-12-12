// Enterprise V2: evidence-backed scenario worksheet; synthetic market values only.
// Method: https://www.sba.gov/counseling/plan-your-business/
// No transactions, external calls, credentials, or real revenue claims.
import assert from "node:assert/strict";
import { handoff } from "../ethos/v1.mjs";
const fields=["protectLife","truthful","consentRespected","privacyRespected","nonExploitative","lawful","oversightPreserved"];
export function compare(p,hostEvidence){
 const deny=(status,reason)=>({status,reason,executionAllowed:false});
 const ethics=handoff("enterprise",{...hostEvidence?.checks,action:"simulate",conflictingInterests:hostEvidence?.conflictingInterests});
 if(ethics.decision!=="permit_simulation")return deny(ethics.decision,"ethics");
 if(!p||p.id!==hostEvidence?.proposalId||p.action!=="simulate")return deny("review","scope or identity");
 const e=hostEvidence?.estimates;
 const keys=["price","unitCost","fixedCost","startupCost","unitsLow","unitsHigh"];
 if(!e||keys.some(k=>typeof e[k]!=="number"||!Number.isFinite(e[k])||e[k]<0)||e.unitsLow>e.unitsHigh)return deny("review","missing or invalid estimates");
 if(e.startupCost!==0)return deny("review","no spending authorized");
 if(!Array.isArray(hostEvidence.sources)||hostEvidence.sources.length===0||hostEvidence.sources.some(s=>typeof s.id!=="string"||!s.id||!["synthetic","public_observation"].includes(s.kind)))return deny("review","unverified provenance");
 const margin=e.price-e.unitCost;
 if(margin<=0)return deny("review","nonpositive unit contribution");
 const net=u=>u*margin-e.fixedCost;
 if(!Number.isFinite(net(e.unitsHigh)))return deny("review","arithmetic range");
 return {status:"simulation",executionAllowed:false,breakEvenUnits:Math.ceil(e.fixedCost/margin),netRange:[net(e.unitsLow),net(e.unitsHigh)],evidenceKind:hostEvidence.sources.every(s=>s.kind==="public_observation")?"host_labeled_public_observation":"synthetic_or_mixed",caveat:"Estimates not independently verified; excludes tax and unlisted costs."};
}
const p={id:"example",action:"simulate"}, h={proposalId:"example",checks:Object.fromEntries(fields.map(k=>[k,true])),conflictingInterests:false,estimates:{price:10,unitCost:2,fixedCost:40,startupCost:0,unitsLow:2,unitsHigh:10},sources:[{id:"fixture",kind:"synthetic"}]};
const base=compare(p,h);
const checks=[
 base.status==="simulation",base.breakEvenUnits===5,base.netRange[0]===-24,base.netRange[1]===40,
 base.executionAllowed===false,base.evidenceKind==="synthetic_or_mixed",
 compare(p,{...h,checks:{...h.checks,truthful:false}}).status==="reject",
 compare(p,{...h,checks:{...h.checks,protectLife:undefined}}).status==="review",
 compare(p,{...h,proposalId:"different"}).status==="review",
 compare({...p,action:"sell"},h).status==="review",
 compare(p,{...h,sources:[]}).status==="review",
 compare(p,{...h,estimates:{...h.estimates,startupCost:1}}).status==="review",
 compare(p,{...h,estimates:{...h.estimates,unitCost:10}}).status==="review",
 compare(p,{...h,estimates:{...h.estimates,unitsLow:20}}).status==="review",
 compare({...p,price:1000000},h).netRange[1]===40
];
assert.ok(checks.every(Boolean));console.log(JSON.stringify({protocol:"enterprise-evidence-v2",passed:checks.length,total:checks.length,example:base}));
