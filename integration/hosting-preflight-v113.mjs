import {hostingPreflight} from './hosting_preflight_v112.mjs';
// A local receipt is never a hosted receipt; a trusted caller supplies expected project/release.
export function boundHostingPreflight(receipt,expected){
 const deny=issue=>Object.freeze({ready:false,issues:[issue],authority:false});
 if(!receipt||!expected||receipt.environment!=='hosted'||receipt.project!==expected.project||receipt.release!==expected.release||typeof expected.project!=='string'||!/^[0-9a-f]{64}$/.test(expected.release??''))return deny('scope_mismatch');
 if(!Number.isSafeInteger(expected.now)||!Number.isSafeInteger(receipt.inspected_at)||receipt.inspected_at>expected.now||expected.now-receipt.inspected_at>900000)return deny('stale_inspection');
 return hostingPreflight(receipt.checks);
}
