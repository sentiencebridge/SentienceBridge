import {suggest} from './feedback-history-v75.mjs';
const tiers=['easy','medium','hard'];const feedbacks=['too_easy','just_right','too_hard'];
// Player-controlled, local, no telemetry. Two consistent feedback signals before automatic tier movement.
export function nextProgress({seed,tier,history=[],feedback=[],adaptive=true,override=null}){
 if(!tiers.includes(tier)||typeof adaptive!=='boolean'||!Array.isArray(feedback)||feedback.length>128||feedback.some(f=>!feedbacks.includes(f))||override!==null&&!tiers.includes(override))throw Error('progress');
 const recent=feedback.slice(-2),agreed=recent.length===2&&recent[0]===recent[1]?recent[0]:'just_right';
 const selected=override??tier;const change=adaptive&&override===null?agreed:'just_right';
 const challenge=suggest(seed,selected,change,history);return {challenge,feedbackCount:feedback.length,manual:override!==null||!adaptive,telemetry:false};
}