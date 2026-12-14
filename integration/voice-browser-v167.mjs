import {bindVoiceControls} from './voice-controls-v166.mjs';
// Mount only after trusted host has authorized the owner. Transport remains host-owned.
export function mountAuthorizedVoice(host,root){
 if(host.isAuthorized()!==true)throw Error('owner required');
 const get=id=>{const el=root.querySelector('#'+id);if(!el)throw Error('missing control');return el};
 return bindVoiceControls({...host,listen:get('listen'),send:get('send'),speak:get('speak'),transcript:get('transcript'),status:get('status')});
}
