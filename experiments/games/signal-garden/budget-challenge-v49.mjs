import {newGame,move} from './engine.mjs';import {solve} from './solver-v2.mjs';
// Optional independent route challenge: recover all seeds without exceeding a chosen move budget.
export function challengeV49(seed,slack=2){if(!Number.isInteger(slack)||slack<0||slack>8)throw Error('slack');const g=newGame(seed),r=solve(g);if(!r)return null;let s=g;for(const d of r)s=move(s,d);if(!s.won)return null;return {seed,par:r.length,budget:r.length+slack};}
export function gradeV49(seed,actions,slack=2){const c=challengeV49(seed,slack);if(!c||!Array.isArray(actions)||actions.length>128)return null;let g=newGame(seed);for(const d of actions){const n=move(g,d);if(n===g)return null;g=n;}return {complete:g.won,withinBudget:g.won&&g.moves<=c.budget,moves:g.moves,budget:c.budget};}
