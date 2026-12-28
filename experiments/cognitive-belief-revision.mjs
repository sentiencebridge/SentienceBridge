// Belief revision from independent, explicit evidence; does not rewrite original claims.
const valid=new Set(['supports','contradicts']);
export function emptyBeliefs(){return {version:1,claims:{},history:[]};}
export function reviseBelief(state,observation){
 if(!state||state.version!==1||!state.claims||!Array.isArray(state.history))throw new TypeError('Invalid belief state');
 const {claimId,evidenceId,source,stance}=observation??{};
 if(typeof claimId!=='string'||!/^[a-z][a-z0-9_-]{1,63}$/.test(claimId)||typeof evidenceId!=='string'||!evidenceId.trim()||typeof source!=='string'||!source.trim()||!valid.has(stance))throw new TypeError('Invalid evidence');
 const before=state.claims[claimId]??{assessment:'unassessed',evidence:[]};
 if(before.evidence.some(e=>e.evidenceId===evidenceId))throw new Error('Duplicate evidence id');
 const evidence=[...before.evidence,{evidenceId,source,stance}];
 // A single source can only contribute once per stance; contradictory claims
 // from the same source do not become independent corroboration.
 const supportSources=new Set(evidence.filter(e=>e.stance==='supports').map(e=>e.source));
 const contradictionSources=new Set(evidence.filter(e=>e.stance==='contradicts').map(e=>e.source));
 const independentSupport=[...supportSources].filter(s=>!contradictionSources.has(s)).length;
 const independentContradictions=[...contradictionSources].filter(s=>!supportSources.has(s)).length;
 const assessment=independentSupport&&independentContradictions?'contested':independentSupport>=2?'provisionally-supported':independentContradictions>=2?'provisionally-rejected':'insufficient-independent-evidence';
 const after={assessment,evidence};
 return {version:1,claims:{...state.claims,[claimId]:after},history:[...state.history,{claimId,evidenceId,previous:before.assessment,next:assessment,source}]};
}
