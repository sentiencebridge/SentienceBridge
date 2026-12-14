import {voiceTurn} from './voice-turn-v158.mjs';import {bindVoiceLifecycle} from './voice-lifecycle-v159.mjs';
// A single mounted voice session. The supplied authenticated owner transport remains the security boundary.
// Revocation permanently closes this session; the caller must create a fresh authenticated session.
export function mountOwnerVoice({invoke,show,voice,document,window,subscribeRevocation}){
 let revoked=false;
 const turn=voiceTurn({invoke:r=>revoked||document.visibilityState!=='visible'?null:invoke(r),show,voice});
 const close=bindVoiceLifecycle({turn,document,window,subscribeRevocation:cancel=>subscribeRevocation(()=>{revoked=true;cancel();})});
 const pagehide=()=>{if(!revoked){revoked=true;turn.cancel();}};
 window.addEventListener('pagehide',pagehide);
 return Object.freeze({submit:text=>revoked||document.visibilityState!=='visible'?Promise.resolve(false):turn.submit(text),speak:()=>!revoked&&document.visibilityState==='visible'&&turn.speak(),dispose(){revoked=true;window.removeEventListener('pagehide',pagehide);close();}});
}
