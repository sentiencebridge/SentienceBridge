import {reviewProposal} from './proposal-review-v64.mjs';
// Compare proposal to a new independently retained head; never treat changed evidence as automatically resolved.
export function reconcileProposal(selected,items,heads){const review=reviewProposal(selected,items,heads);if(review)return {status:'still_requires_review',review,authority:false};return {status:'no_longer_current',review:null,authority:false};}
