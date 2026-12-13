import {validateShift} from './group-shift-v69.mjs';
// No policy may be reinstated using the same failed holdout as calibration.
export function revisePolicy(calibration,holdout,recovery,rules,options={}){
 const all=[calibration,holdout,recovery];if(all.some(x=>!Array.isArray(x)))throw Error('invalid sets');
 const seen=new Set();for(const rows of all){const g=new Set(rows.map(x=>x?.group));for(const id of g){if(seen.has(id))throw Error('overlapping provenance');seen.add(id);}}
 const initial=validateShift(calibration,holdout,rules,options);
 if(initial.status!=='withhold_under_shift')return {status:initial.status,initial,authority:false};
 // Recovery is a fresh validation of the original fixed rule, not retraining on failed data.
 const check=validateShift(calibration,recovery,[rules[initial.selected]],options);
 return {status:check.status==='supported_on_holdout'?'recovery_support_only':'remain_withheld',initial,recovery:check,authority:false};
}
