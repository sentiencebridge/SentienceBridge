import {rankCurrent} from './proposal-current-v63.mjs';
import {reviewProposal} from './proposal-review-v64.mjs';
// A proposal falling below display rank eight does not mean the evidence was resolved.
// Revalidate each candidate against independently retained current heads.
export function reconcileProposalV66(selected,items,heads){
 const retired={status:'no_longer_current',review:null,authority:false};
 if(!selected||typeof selected.digest!=='string'||typeof selected.question!=='string'||!Array.isArray(items)||items.length>64||!(heads instanceof Map))return retired;
 for(const item of items){
  const candidate=rankCurrent([item],heads,1)[0];
  if(candidate?.digest!==selected.digest||candidate.question!==selected.question)continue;
  const review=reviewProposal(selected,[item],heads);
  if(review)return {status:'still_requires_review',review,authority:false};
 }
 return retired;
}
