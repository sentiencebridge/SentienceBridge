import {suggestedBand} from './adaptive-challenge-v30.mjs';
// Explanations use only validated history; distinguish insufficient data from mixed results.
export function explainSuggestionV39(history){
 const valid=Array.isArray(history)&&history.length>=2&&history.length<=5&&history.every(r=>r&&Number.isSafeInteger(r.moves)&&Number.isSafeInteger(r.optimal)&&r.optimal>=1&&r.moves>=r.optimal&&Number.isSafeInteger(r.hints)&&r.hints>=0&&Number.isSafeInteger(r.undos)&&r.undos>=0);
 if(!valid)return {band:'standard',reason:'Not enough valid completed routes to personalize difficulty.',optional:true,samples:0};
 const band=suggestedBand(history);
 const reason=band==='expert'?'All recent routes were near optimal without hints or undos.':band==='relaxed'?(history.every(r=>r.hints>=3)?'Every recent route used at least three hints.':'Every recent route took at least 1.8 times the optimal moves.'):'Recent routes do not consistently support a difficulty change.';
 return {band,reason,optional:true,samples:history.length};
}
