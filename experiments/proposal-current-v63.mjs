import {rankProposals} from './proposal-ranking-v62.mjs';
// The caller supplies independently retained current case heads; never infer trust from an incoming snapshot.
export function rankCurrent(items,heads,limit=3){if(!Array.isArray(items)||items.length>64||!(heads instanceof Map))return [];return rankProposals(items.filter(x=>{try{return heads.get(x.snapshot.body.id)===x.retained;}catch{return false;}}),limit);}
