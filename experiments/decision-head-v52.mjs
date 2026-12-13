import {verifyEnvelope} from './decision-snapshot-v51.mjs';
// Trusted in-memory head, no external write authority. Reject same-revision forks and rollback.
export function headStore(){const heads=new Map();return {advance(s,retained){if(!verifyEnvelope(s,retained))return false;const {id,revision}=s.body,old=heads.get(id);if(old&&(revision<old.revision||revision===old.revision&&retained!==old.digest))return false;heads.set(id,{revision,digest:retained});return true;},current(id){const h=heads.get(id);return h?{...h}:null;}};}
