import {snapshot,verify} from './decision-snapshot-v49.mjs';
export function verifyEnvelope(s,retained){
 if(!s||Object.getPrototypeOf(s)!==Object.prototype||Object.keys(s).length!==2||!Object.hasOwn(s,'body')||!Object.hasOwn(s,'digest')||typeof retained!=='string'||!/^[a-f0-9]{64}$/.test(retained))return false;
 return verify(s,retained);
}
export {snapshot};
