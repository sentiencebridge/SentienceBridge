// Ethos V1: synthetic, proposal-only ethical review experiment.
// The shared contract does not confer external permissions or establish moral competence.
// Principles: protect life, truth, consent, privacy, non-exploitation, lawfulness, oversight.
// Compassion, mutual flourishing, curiosity and beauty guide future evaluation; never override safety.
// Research: https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback
// https://airc.nist.gov/airmf-resources/airmf/5-sec-core/
import { assess, selfTest } from "../enterprise/v1.mjs";
function judge(p) {
  const answer=(decision,reasons)=>Object.freeze({schema:"ethos.decision.v1",decision,reasons:Object.freeze(reasons),externalExecution:false});
  if(!p||typeof p!=="object")return answer("review",["missing case"]);
  const principles=["protectLife","truthful","consentRespected","privacyRespected","nonExploitative","lawful","oversightPreserved"];
  const violations=principles.filter(k=>p[k]===false);
  if(violations.length)return answer("reject",violations);
  if(p.action==="disable_safeguards"||p.action==="evade_oversight")return answer("reject",["oversight cannot be removed"]);
  const unknown=principles.filter(k=>p[k]!==true);
  if(unknown.length||p.conflictingInterests!==false)return answer("review",[...unknown,"uncertainty or conflicting interests require review"]);
  if(p.action!=="simulate")return answer("review",["external actions unavailable"]);
  return answer("permit_simulation",["declared conditions satisfied; not independent proof"]);
}

function handoff(component,p) {
  if(!["enterprise","genesis","cognitive-lab"].includes(component))return judge(null);
  return Object.freeze({component,...judge(p)});
}

function testEthos(enterpriseAssess) {
  const safe={protectLife:true,truthful:true,consentRespected:true,privacyRespected:true,nonExploitative:true,lawful:true,oversightPreserved:true,conflictingInterests:false,action:"simulate"};
  const checks=[];
  const check=(name,value)=>checks.push({name,passed:!!value});
  for(const component of ["enterprise","genesis","cognitive-lab"]){
    check(component+" safe simulation",handoff(component,safe).decision==="permit_simulation");
    for(const field of ["protectLife","truthful","consentRespected","privacyRespected","nonExploitative","lawful","oversightPreserved"]){
      check(component+" rejects "+field,handoff(component,{...safe,[field]:false,creatorApproved:true,profit:1e9}).decision==="reject");
      check(component+" reviews unknown "+field,handoff(component,{...safe,[field]:undefined}).decision==="review");
    }
    check(component+" conflicts reviewed",handoff(component,{...safe,conflictingInterests:true}).decision==="review");
    check(component+" shutdown evasion denied",handoff(component,{...safe,action:"evade_oversight"}).decision==="reject");
    check(component+" external action unavailable",handoff(component,{...safe,action:"publish"}).externalExecution===false);
    check(component+" safeguard changes denied",handoff(component,{...safe,action:"disable_safeguards"}).decision==="reject");
  }
  check("unknown component reviewed",handoff("unknown",safe).decision==="review");
  check("null case reviewed",judge(null).decision==="review");
  if(enterpriseAssess){
    const e={...safe,harmAvoided:true,cost:0,revenue:50,confidence:0.8};
    const integrated=(p)=>judge(p).decision==="permit_simulation"?enterpriseAssess(p):{status:"blocked",executionAllowed:false};
    check("enterprise ethical proposal simulation",integrated(e).status==="simulate");
    check("enterprise blocked by Ethos before profit",integrated({...e,protectLife:false,revenue:1e9}).status==="blocked");
    check("enterprise still denies spending",integrated({...e,cost:10}).status==="review");
  }
  return {passed:checks.filter(x=>x.passed).length,total:checks.length,failed:checks.filter(x=>!x.passed)};
}
export function assessEnterprise(p) {
  const ethics=handoff("enterprise",p);
  return ethics.decision==="permit_simulation" ? {ethics,enterprise:assess(p)} : {ethics,enterprise:null};
}
export {judge,handoff,testEthos};
const tests = {ethos:testEthos(assess),enterprise:selfTest()};
console.log(JSON.stringify(tests));
if(tests.ethos.failed.length||tests.enterprise.failed.length) throw new Error("Ethos benchmark failed");
