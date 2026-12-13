import {nextProgress} from './progression-v76.mjs';
const tiers=['easy','medium','hard'],valid=x=>Number.isInteger(x)&&x>=0&&x<=4294967295,assess=['too_easy','just_right','too_hard'];
// Local versioned checkpoint; no analytics, personal identifiers, or hidden feedback.
export function resumeSession(saved){
 if(!saved||saved.version!==78||!valid(saved.seed)||!tiers.includes(saved.tier)||typeof saved.adaptive!=='boolean'||!Array.isArray(saved.completed)||saved.completed.length>128||new Set(saved.completed).size!==saved.completed.length||saved.completed.some(x=>!valid(x))||!Array.isArray(saved.feedback)||saved.feedback.length!==saved.completed.length||saved.feedback.some(x=>!assess.includes(x)))throw Error('save');
 let {seed,tier,adaptive}=saved,completed=saved.completed.slice(),feedback=saved.feedback.slice(),current=null;
 return Object.freeze({next(){if(current)return {...current};current=nextProgress({seed,tier,history:completed,feedback,adaptive}).challenge;return current?{...current}:null;},finish(id,f){if(!current||current.seed!==id||!assess.includes(f)||completed.length>=128)return false;completed.push(id);feedback.push(f);tier=current.tier;current=null;return true;},setAdaptive(v){if(typeof v!=='boolean')throw Error('adaptive');adaptive=v;},save(){return {version:78,seed,tier,adaptive,completed:completed.slice(),feedback:feedback.slice()};}});
}