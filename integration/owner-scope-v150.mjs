import {privateInterface} from './principal-binding-v149.mjs';
// Owner-only adapter; trusted external authentication still required.
export function ownerInterface(authenticate,owner,options={}){if(typeof owner!=='string'||!owner)throw Error('owner');return privateInterface(async credential=>{const principal=await authenticate(credential);return principal===owner?principal:null;},options);}