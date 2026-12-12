import {move} from './engine.mjs';
// Undo uses immutable engine snapshots. Bound memory to 256 successful moves.
export function session(game){return {game,history:[],hints:0,undos:0};}
export function step(s,d){const game=move(s.game,d);if(game===s.game)return s;return {...s,game,history:[...s.history,s.game].slice(-256)};}
export function undo(s){if(!s.history.length)return s;return {...s,game:s.history.at(-1),history:s.history.slice(0,-1),undos:s.undos+1};}
export function hintUsed(s){return {...s,hints:s.hints+1};}
