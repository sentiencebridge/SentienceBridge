// Read-only provenance diagnostics: identical text is a duplicate signal, not proof of common origin.
// Explicit origin metadata remains the only basis for collapsing independent votes.
const normalizeText=text=>text.trim().replace(/\s+/g,' ').toLowerCase();
export function inspectSourceProvenance(memories){
 if(!Array.isArray(memories)||memories.length>200)throw new TypeError('Expected bounded memories');
 const byText=new Map(),byOrigin=new Map();
 for(const [index,m] of memories.entries()){
  if(!m||typeof m.text!=='string'||typeof m.source!=='string'||!m.source.trim())throw new TypeError('Source-attributed text required');
  if(m.text.length>4000)throw new TypeError('Evidence text too long');
  if(m.origin!==undefined&&(typeof m.origin!=='string'||!m.origin.trim()))throw new TypeError('Invalid explicit origin');
  const text=normalizeText(m.text);
  if(text){const items=byText.get(text)||[];items.push({index,source:m.source});byText.set(text,items);}
  if(m.origin){const items=byOrigin.get(m.origin.trim())||[];items.push({index,source:m.source});byOrigin.set(m.origin.trim(),items);}
 }
 return {
  possibleDuplicates:[...byText.values()].filter(items=>new Set(items.map(x=>x.source)).size>1),
  sharedOrigins:[...byOrigin.entries()].filter(([,items])=>items.length>1).map(([origin,items])=>({origin,items})),
  caveat:'Matching text is only a review signal; never automatically equate origins or discount independent evidence without explicit lineage.'
 };
}
