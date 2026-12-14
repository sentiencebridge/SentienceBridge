// V7: raw language questions with explicit evidence availability, never answers.
import {languageEpisode} from './experience-v6.mjs';
export function boundedLanguageEpisode(catalog,world,journal,request){
 if(!request||Object.getPrototypeOf(request)!==Object.prototype||Object.keys(request).some(k=>!['text','asOf','limit'].includes(k)))throw Error('request shape');
 const p=languageEpisode(catalog,world,journal,request);
 return {...p,availableSequences:p.events.map(e=>e.sequence),capability:'simulated-two-plant-trial-comparison',scopeAssessment:'unassessed',authority:false,ingestion:false};
}
