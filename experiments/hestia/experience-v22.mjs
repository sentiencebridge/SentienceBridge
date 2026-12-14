import {reviewReflection,verifyReflection} from './experience-v21.mjs';
import {parseSequence} from './experience-v20.mjs';
// Read-only reflection from a bounded text request. No persistent ingestion.
export function reflectText(c,w,j,text){const q=parseSequence(text);return q?reviewReflection(c,w,j,q):Object.freeze({status:'abstain',authority:false,ingestion:false})}
export function verifyTextReflection(c,w,j,text,r){const q=parseSequence(text);return !!q&&verifyReflection(c,w,j,q,r)}
