import {evidenceReview} from './inventory-evidence-v35.mjs';
// Hash exact source text, not operator identity or physical truth.
export async function provenanceReview(e,a,b,metadataText,subtle=globalThis.crypto?.subtle){
 if(!subtle||typeof metadataText!=='string'||metadataText.length>100000)throw Error('Invalid provenance input');
 const r=evidenceReview(e,a,b,JSON.parse(metadataText));if(r.status!=='review_only')return r;
 const hash=async text=>Array.from(new Uint8Array(await subtle.digest('SHA-256',new TextEncoder().encode(text))),v=>v.toString(16).padStart(2,'0')).join('');
 const keys=['expected','first','second','metadata'];const digests=await Promise.all([e,a,b,metadataText].map(hash));
 return {...r,source_sha256:Object.fromEntries(keys.map((k,i)=>[k,digests[i]])),provenance:'exact_input_text_not_authenticated'};
}
