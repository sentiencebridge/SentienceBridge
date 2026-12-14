import {conversationalVoice} from './conversational-voice-v165.mjs';
// Host supplies authenticated transport. Never automatically submit or speak.
export function bindVoiceControls({listen,send,speak,transcript,status, ...host}){
 let disposed=false;
 const v=conversationalVoice({...host,review:t=>{if(!disposed){transcript.value=t;status.textContent='Review transcript before sending.'}}});
 const active=()=>{try{return !disposed&&host.isAuthorized()===true&&host.document.visibilityState==='visible'}catch{return false}};
 const clear=()=>{transcript.value='';status.textContent='Voice unavailable';listen.disabled=send.disabled=speak.disabled=true};
 const onListen=async()=>{if(!active())return clear();status.textContent=await v.listen()?'Listening locally':'Local recognition unavailable'};
 const onSend=async()=>{if(!active())return clear();const t=transcript.value;transcript.value='';status.textContent=await v.submitReviewed(t)?'Reply ready':'Not sent'};
 const onSpeak=()=>{if(!active())return clear();v.speak()};
 listen.addEventListener('click',onListen);send.addEventListener('click',onSend);speak.addEventListener('click',onSpeak);
 const off=host.subscribeRevocation(clear);
 const hide=()=>{if(!active())clear()};host.document.addEventListener('visibilitychange',hide);host.window.addEventListener('pagehide',clear);
 return ()=>{if(disposed)return;disposed=true;clear();v.dispose();off();listen.removeEventListener('click',onListen);send.removeEventListener('click',onSend);speak.removeEventListener('click',onSpeak);host.document.removeEventListener('visibilitychange',hide);host.window.removeEventListener('pagehide',clear)};
}
