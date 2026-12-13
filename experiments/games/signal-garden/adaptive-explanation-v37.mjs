import {suggestedBand} from './adaptive-challenge-v30.mjs';
export function explainSuggestion(history){const band=suggestedBand(history);return {band,reason:band==='expert'?'Recent routes were near optimal without hints or undos.':band==='relaxed'?'Recent routes took extra moves or frequent hints.':'A balanced challenge is suggested.',optional:true};}
