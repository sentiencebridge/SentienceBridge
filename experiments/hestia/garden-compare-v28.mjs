import {observeGardenPattern,verifyGardenPattern} from './garden-pattern-v26.mjs';
export function compareGarden(c,w,j,a,b){
 if(!a||!b||!verifyGardenPattern(c,w,j,{count:a.observation?.count,pattern:a.observation?.pattern},a)||!verifyGardenPattern(c,w,j,{count:b.observation?.count,pattern:b.observation?.pattern},b)||a.observation.count!==b.observation.count||a.evidenceId===b.evidenceId||a.observation.pattern===b.observation.pattern)return null;
 return Object.freeze({status:'available',scope:'synthetic-geometry',count:a.observation.count,patterns:Object.freeze([a.observation.pattern,b.observation.pattern]),moreUniform:a.observation.cvNearest<b.observation.cvNearest?a.observation.pattern:b.observation.cvNearest<a.observation.cvNearest?b.observation.pattern:'tie',spacingDelta:a.observation.cvNearest-b.observation.cvNearest,evidenceIds:Object.freeze([a.evidenceId,b.evidenceId]),authority:false,ingestion:false,claimClass:'geometry-not-beauty-or-biological-proof'})
}
export function compareRequests(c,w,j,a,b){return compareGarden(c,w,j,observeGardenPattern(c,w,j,a),observeGardenPattern(c,w,j,b))}
