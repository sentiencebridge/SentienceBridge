// Conservative, deterministic provenance normalization. No external network or trust scoring.
// Only explicit origins and exact normalized full-text duplicates are grouped.
const normalizeText=text=>text.trim().replace(/\s+/g,' ').toLowerCase();
export function canonicalizeEvidenceSources(memories){
 if(!Array.isArray(memories)||memories.length>200)throw new TypeError('Expected bounded memories');
 const exactOrigins=new Map();
 return memories.map((m,index)=>{
  if(!m||typeof m.text!=='string'||typeof m.source!=='string'||!m.source.trim())throw new TypeError('Source-attributed text required');
  if(m.origin!==undefined&&(typeof m.origin!=='string'||!m.origin.trim()))throw new TypeError('Invalid explicit origin');
  const text=normalizeText(m.text);
  if(text.length>4000)throw new TypeError('Evidence text too long');
  // Empty content cannot establish shared provenance.
  const explicit=m.origin?.trim();
  if(explicit)return {...m,source:'origin:'+explicit};
  if(!text)return {...m};
  // First source wins as the canonical label for exact duplicates.
  if(!exactOrigins.has(text))exactOrigins.set(text,m.source.trim());
  return {...m,source:'exact:'+exactOrigins.get(text)};
 });
}
