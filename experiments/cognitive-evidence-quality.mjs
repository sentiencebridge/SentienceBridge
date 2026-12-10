// Evidence provenance completeness is not truth, authority, or source reliability.
export function assessEvidenceProvenance(memories){
 if(!Array.isArray(memories)||memories.length>200)throw new TypeError('Expected bounded evidence');
 const items=memories.map((m,index)=>{
  if(!m||typeof m.text!=='string'||typeof m.source!=='string'||!m.source.trim())throw new TypeError('Source-attributed text required');
  if(m.origin!==undefined&&(typeof m.origin!=='string'||!m.origin.trim()))throw new TypeError('Invalid origin');
  if(m.retrievedAt!==undefined&&(typeof m.retrievedAt!=='string'||!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$/.test(m.retrievedAt)||!Number.isFinite(Date.parse(m.retrievedAt))))throw new TypeError('Invalid retrieval timestamp');
  const fields={source:true,origin:Boolean(m.origin),retrievedAt:Boolean(m.retrievedAt)};
  return {index,fields,provenanceComplete:fields.origin&&fields.retrievedAt,quality:'unverified'};
 });
 return {items,completeCount:items.filter(x=>x.provenanceComplete).length,total:items.length,caveat:'Metadata completeness does not establish independence, factual accuracy, authority, or trustworthiness. All content remains unverified.'};
}
