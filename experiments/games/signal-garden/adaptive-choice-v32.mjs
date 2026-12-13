import {suggestedBand} from './adaptive-challenge-v30.mjs';import {challenge,bands} from './challenge-v3.mjs';
// Never force adaptation; the explicit choice wins, and a recommendation alone does not start a game.
export function chooseChallenge(seed,history,choice){const suggestion=suggestedBand(history);if(choice===null)return {suggestion,game:null};if(choice!=='suggested'&&!Object.hasOwn(bands,choice))return {suggestion,game:null};return {suggestion,game:challenge(seed,choice==='suggested'?suggestion:choice)};}
