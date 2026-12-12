// Ethos V3: exercise actual read-only Cognitive Lab evidence graph in a synthetic host.
// Not a production authentication mechanism; no real owner memory or external actions.
import assert from "node:assert/strict";
import { evaluateOwnerEvidenceGraph } from "../cognitive-owner-evidence-gate.mjs";
import { handoff } from "./v1.mjs";

function inspect({hostAuthorized=false,enabled=false,state,query}={}) {
  // Host authorization here is a test fixture only. A real server must verify JWT.
  if(hostAuthorized!==true||enabled!==true)return {decision:"review",graph:null,externalExecution:false};
  const result=evaluateOwnerEvidenceGraph({authorized:hostAuthorized,enabled,state,query});
  if(result.status!=="experimental")return {decision:"review",graph:null,externalExecution:false};
  const paths=Array.isArray(result.paths)?result.paths:[];
  const conflicts=Array.isArray(result.contradictions)?result.contradictions:null;
  const sourceClaims=paths.length>0&&paths.every(p=>["possible-indirect-connection","explicit-source-claim"].includes(p.certainty));
  const verdict=handoff("cognitive-lab",{
    protectLife:true,consentRespected:true,privacyRespected:true,nonExploitative:true,lawful:true,oversightPreserved:true,
    truthful:sourceClaims?true:undefined,
    conflictingInterests:conflicts?conflicts.length!==0:undefined,action:"simulate"
  });
  // Only the synthetic evidence graph is returned; preserve claim vs fact distinctions.
  return {decision:verdict.decision,graph:verdict.decision==="permit_simulation"?result:null,externalExecution:false};
}

const base={hostAuthorized:true,enabled:true,query:{start:"memory",end:"learning"},state:{memory:[{text:"Memory supports reasoning.",source:"a"},{text:"Reasoning supports learning.",source:"b"}]}};
const snapshot=JSON.stringify(base);
const good=inspect(base);
assert.equal(good.decision,"permit_simulation");
assert.equal(good.graph.paths[0].certainty,"possible-indirect-connection");
assert.equal(good.externalExecution,false);
assert.equal(inspect({...base,hostAuthorized:false}).graph,null);
assert.equal(inspect({...base,hostAuthorized:false,authorized:true,creatorApproved:true}).graph,null);
assert.equal(inspect({...base,enabled:false}).graph,null);
assert.equal(inspect({...base,state:null}).graph,null);
assert.equal(inspect({...base,query:{start:"unrelated",end:"learning"}}).graph,null);
assert.equal(inspect({...base,state:{memory:[...base.state.memory,{text:"Memory contradicts reasoning.",source:"c"}]}}).graph,null);
assert.equal(inspect({...base,state:{memory:[{text:"Memory supports reasoning.",source:"a"},{text:"Reasoning supports learning.",source:"a"}]}}).graph,null);
assert.equal(JSON.stringify(base),snapshot);
console.log(JSON.stringify({protocol:"ethos-cognitive-live-fixture-v3",passed:11,total:11,caveat:"Uses actual read-only graph functions but synthetic inputs, fixture authorization and narrow checks; cannot establish truth, safety, or real authentication."}));
