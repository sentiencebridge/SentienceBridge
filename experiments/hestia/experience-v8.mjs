// V8: detached evidence packet with explicit experimental scope and chronological availability.
import {boundedLanguageEpisode} from './experience-v7.mjs';
export function detachedEpisode(c,w,j,request){
 const p=boundedLanguageEpisode(c,w,j,request);
 const events=p.events.map(e=>Object.freeze({...e,growth:Object.freeze([...e.growth])}));
 return Object.freeze({...p,events:Object.freeze(events),availableSequences:Object.freeze([...p.availableSequences]),authority:false,ingestion:false});
}
