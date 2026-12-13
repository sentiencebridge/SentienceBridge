import {nextProgress} from './progression-v76.mjs';
const tiers=['easy','medium','hard'],validSeed=n=>Number.isSafeInteger(n)&&n>=0&&n<=4294967295;
export function createSession(seed,tier='medium'){
 if(!validSeed(seed)||!tiers.includes(tier))throw Error('session');
 let completed=[],feedback=[],current=null,adaptive=true,override=null;
 return Object.freeze({setDifficulty(value){if(value!==null&&!tiers.includes(value))throw Error('tier');override=value;},setAdaptive(value){if(typeof value!=='boolean')throw Error('adaptive');adaptive=value;},
 next(){if(current)return {...current};const r=nextProgress({seed,tier,history:completed,feedback,adaptive,override});current=r.challenge;return current?{...current}:null;},
 finish(id,assessment){if(!current||id!==current.seed||!['too_easy','just_right','too_hard'].includes(assessment)||completed.length>=128)return false;completed.push(id);feedback.push(assessment);tier=current.tier;current=null;return true;},
 status(){return {completed:completed.length,tier,adaptive,override,telemetry:false};}});
}