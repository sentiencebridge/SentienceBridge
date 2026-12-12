import {strictJSON} from './strict-json-v53.mjs';import {provenanceReview as base} from './inventory-provenance-v37.mjs';
// Enforce identical validation for programmatic and browser entry points.
export async function provenanceReview(e,a,b,metadata,subtle=globalThis.crypto?.subtle){
 strictJSON(metadata);return base(e,a,b,metadata,subtle);
}
