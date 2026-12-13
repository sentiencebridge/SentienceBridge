import {canonical} from './decision-snapshot-v49.mjs';import {verifiedWireBundle} from './verified-output-v56.mjs';
import {createHash} from 'node:crypto';
// Expected bundle digest is supplied by a separate trusted reader; never infer it from received bytes.
export function verifyRetainedBundle(raw,heads,expected){
 if(typeof raw!=='string'||raw.length>2097152||typeof expected!=='string'||!/^[a-f0-9]{64}$/.test(expected))return null;
 try{const b=JSON.parse(raw);if(canonical(b)!==raw||!b?.body||b.digest!==expected||createHash('sha256').update(canonical(b.body)).digest('hex')!==expected)return null;
 const derived=verifiedWireBundle(b.body.outputs.map(canonical),heads);return derived&&canonical(derived)===raw?derived:null;}catch{return null;}
}
