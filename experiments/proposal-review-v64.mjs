import {rankCurrent} from './proposal-current-v63.mjs';
// Recompute from current evidence when presenting a selected proposal for review.
export function reviewProposal(selected,items,heads){if(!selected||typeof selected.digest!=='string'||typeof selected.question!=='string')return null;const current=rankCurrent(items,heads,8).find(p=>p.digest===selected.digest&&p.question===selected.question);return current?Object.freeze({kind:'research_review',digest:current.digest,question:current.question,reason:current.reason,authority:false,requires_owner_approval:true,max_external_calls:0}):null;}
