import {mountDeviceAthena} from './athena-browser-v225.mjs';
// Explicit host dependency; no credential injection, network origin changes or automatic speech.
export async function startStaging({client,ownerId,window,document}){const status=document.getElementById('status');if(window?.isSecureContext!==true||!client?.auth?.getUser||typeof ownerId!=='string'||!ownerId){if(status)status.textContent='Authenticated staging host required; controls locked.';return null}
 try{const session=await mountDeviceAthena({client,ownerId,window,document});return session??null}catch{if(status)status.textContent='Unable to verify owner session; controls locked.';return null}}
