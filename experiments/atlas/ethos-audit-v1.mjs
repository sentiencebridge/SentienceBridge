// Synthetic independent auditor; actual Ethos signature verification, not a real-world truth oracle.
import {readFileSync} from 'node:fs';
import {generateKeyPairSync,sign,createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
const {verifyApproval}=await import(pathToFileURL(process.argv[2]).href);
const rows=JSON.parse(readFileSync(0,'utf8'));if(rows.length>4000)throw Error('bound');
const {publicKey,privateKey}=generateKeyPairSync('ed25519');
const accepted=rows.map(r=>{const digest=createHash('sha256').update(JSON.stringify([r.id,r.source,r.label,r.truth])).digest('hex');const a={id:r.id,scope:'synthetic-atlas-audit',digest,expires:30};a.signature=sign(null,Buffer.from(JSON.stringify([a.id,a.scope,a.digest,a.expires])),privateKey).toString('base64');if(r.tamper)a.digest='0'.repeat(64);return verifyApproval(a,publicKey,{id:r.id,scope:a.scope,digest},20)});
console.log('AUDIT_RESULT '+JSON.stringify(accepted));
