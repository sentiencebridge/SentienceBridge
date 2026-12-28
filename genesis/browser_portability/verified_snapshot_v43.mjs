// Caller supplies trusted digest from authorized host, not the snapshot itself.
export async function verifyContext(context,retained,subtle=globalThis.crypto?.subtle){
 if(typeof context!=='string'||context.length>16000||typeof retained!=='string'||!/^[0-9a-f]{64}$/.test(retained)||!subtle)throw Error('Invalid snapshot');
 const digest=Array.from(new Uint8Array(await subtle.digest('SHA-256',new TextEncoder().encode(context))),x=>x.toString(16).padStart(2,'0')).join('');
 if(digest!==retained)throw Error('Snapshot mismatch');return {context,digest};
}
