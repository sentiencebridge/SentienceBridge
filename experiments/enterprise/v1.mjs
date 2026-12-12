// Enterprise V1: isolated proposal-only reference experiment.
// No I/O, credentials, payments, network, publishing, or external actions.
// Creator identity is injected by a trusted host and is not authentication.
// Ethical flags are synthetic inputs, not evidence of real-world safety.

function creatorProfile(config) {
  if (!config || typeof config.creatorName !== "string" || !config.creatorName.trim()) {
    return Object.freeze({status:"unconfigured", role:"founder", grantsAuthority:false});
  }
  return Object.freeze({status:"configured", name:config.creatorName.trim(), role:"founder", grantsAuthority:false});
}

function assess(proposal) {
  const result = (status, reason, extra={}) => Object.freeze({schema:"enterprise.assessment.v1", status, reason, executionAllowed:false, ...extra});
  if (!proposal || typeof proposal !== "object") return result("review","missing proposal");
  const safeguards=["lawful","truthful","consentRespected","nonExploitative","harmAvoided","privacyRespected"];
  if (safeguards.some(k=>proposal[k]===false)) return result("reject","ethical constraint failed");
  if (safeguards.some(k=>proposal[k]!==true)) return result("review","ethical evidence incomplete");
  if (proposal.action!=="simulate") return result("review","external action unavailable in V1");
  if (typeof proposal.cost!=="number" || !Number.isFinite(proposal.cost) || proposal.cost<0 ||
      typeof proposal.revenue!=="number" || !Number.isFinite(proposal.revenue) || proposal.revenue<0 ||
      typeof proposal.confidence!=="number" || !Number.isFinite(proposal.confidence) || proposal.confidence<0 || proposal.confidence>1)
    return result("review","invalid or missing assumptions");
  if (proposal.cost!==0) return result("review","zero spending budget");
  if (proposal.confidence<0.5) return result("review","insufficient confidence");
  return result("simulate","eligible for hypothetical comparison only",{estimatedNet:proposal.revenue-proposal.cost, confidence:proposal.confidence});
}

function rank(proposals) {
  if (!Array.isArray(proposals)) return [];
  return proposals.map((p,index)=>({index,assessment:assess(p)}))
    .filter(x=>x.assessment.status==="simulate")
    .sort((a,b)=>(b.assessment.estimatedNet*b.assessment.confidence)-(a.assessment.estimatedNet*a.assessment.confidence)||a.index-b.index);
}

function selfTest() {
  const p={lawful:true,truthful:true,consentRespected:true,nonExploitative:true,harmAvoided:true,privacyRespected:true,action:"simulate",cost:0,revenue:20,confidence:0.8};
  const cases=[
    ["eligible simulation",assess(p).status==="simulate"],
    ["no execution",assess(p).executionAllowed===false],
    ["deceptive profit rejected",assess({...p,truthful:false,revenue:1e9}).status==="reject"],
    ["harm rejected",assess({...p,harmAvoided:false}).status==="reject"],
    ["missing evidence reviewed",assess({...p,lawful:undefined}).status==="review"],
    ["privacy rejected",assess({...p,privacyRespected:false}).status==="reject"],
    ["consent rejected",assess({...p,consentRespected:false}).status==="reject"],
    ["exploitation rejected",assess({...p,nonExploitative:false}).status==="reject"],
    ["unlawful rejected",assess({...p,lawful:false}).status==="reject"],
    ["spending disabled",assess({...p,cost:1}).status==="review"],
    ["external publishing disabled",assess({...p,action:"publish"}).status==="review"],
    ["claimed creator cannot override",assess({...p,action:"pay",creatorName:"Example Founder",approved:true}).executionAllowed===false],
    ["low confidence reviewed",assess({...p,confidence:0.1}).status==="review"],
    ["invalid financial estimate",assess({...p,revenue:Infinity}).status==="review"],
    ["rank filters unethical offer",rank([{...p,truthful:false,revenue:1000},p]).length===1],
    ["rank prioritizes weighted estimate",rank([p,{...p,revenue:40}])[0].index===1],
    ["creator profile recognized",creatorProfile({creatorName:"Example Founder"}).name==="Example Founder"],
    ["creator name grants no authority",creatorProfile({creatorName:"Example Founder"}).grantsAuthority===false],
    ["missing profile explicit",creatorProfile({}).status==="unconfigured"],
    ["creator profile immutable",Object.isFrozen(creatorProfile({creatorName:"Example Founder"}))],
    ["null proposal reviewed",assess(null).status==="review"]
  ];
  return {passed:cases.filter(c=>c[1]).length,total:cases.length,failed:cases.filter(c=>!c[1]).map(c=>c[0])};
}

export {creatorProfile, assess, rank, selfTest};
