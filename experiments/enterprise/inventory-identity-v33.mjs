import {coverageReport} from './inventory-coverage-v31.mjs';
export function strictReview(e,a,b,meta){
 for(const k of ['first','second']){
  const m=meta?.[k];if(!m||['snapshot','session','counter'].some(x=>typeof m[x]!=='string'||!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(m[x])))throw Error('Invalid count identity');
  if(!Array.isArray(m.covered)||new Set(m.covered).size!==m.covered.length)throw Error('Duplicate or invalid coverage');
 }
 return coverageReport(e,a,b,meta);
}
