import {restoreV52,validateV52} from './expedition-progress-v52.mjs';import {expeditionV51} from './expedition-v51.mjs';
// Replay-verified medals and optional difficulty suggestion. No claims about identity or server scores.
export function medalV53(run){if(!run||!validateV52(run.seed,run.routes)||run.routes.length!==3)return null;const p=expeditionV51(run.seed),extra=run.routes.reduce((n,r,i)=>n+r.length-p[i].par,0);return {seed:run.seed,extra,medal:extra===0?'gold':extra<=3?'silver':'bronze',suggestion:extra===0?'expert':extra<=3?'standard':'relaxed'};}
export function readMedalV53(raw){const r=restoreV52(raw);return r?medalV53(r):null;}
