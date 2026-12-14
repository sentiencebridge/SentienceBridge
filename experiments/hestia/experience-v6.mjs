// V6: raw natural-language question, replay-verified memories, no parser or answer.
import {recallTrialSequence} from './experience-v4.mjs';
export function languageEpisode(catalog,world,journal,{text,asOf=128,limit=16}={}){
 if(typeof text!=='string'||text.length<1||text.length>240||!text.trim()||/[\u0000-\u001f\u007f]/.test(text))throw Error('question text');
 const r=recallTrialSequence(catalog,world,journal,asOf,limit);
 return {status:r.events.length>=2?'review-required':'insufficient-evidence',questionText:text,asOf,events:r.events,scope:'toy-simulation',authority:false,ingestion:false};
}
