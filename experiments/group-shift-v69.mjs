import {assessGroups} from './group-calibration-v68.mjs';
// Evaluate a fixed policy on a separate set of provenance groups. No action authority.
export function validateShift(calibration,heldout,rules,options={}){
 if(!Array.isArray(calibration)||!Array.isArray(heldout))throw Error('invalid sets');
 const seen=new Set(calibration.map(x=>x?.group));
 if(heldout.some(x=>seen.has(x?.group)))throw Error('overlapping provenance groups');
 const train=assessGroups(calibration,rules,options);
 if(train.selected===null)return Object.freeze({status:'insufficient_calibration',selected:null,authority:false});
 const check=assessGroups(heldout,[rules[train.selected]],options);
 return Object.freeze({status:check.selected===0?'supported_on_holdout':'withhold_under_shift',selected:train.selected,calibration:train.diagnostics[train.selected],holdout:check.diagnostics[0],authority:false});
}
