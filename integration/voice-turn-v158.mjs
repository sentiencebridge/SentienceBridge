// Voice is an input/output layer, not an authorization boundary.
// invoke must be the existing authenticated, owner-only transport.
export function voiceTurn({invoke,show,voice}) {
 if(typeof invoke!=='function'||typeof show!=='function'||typeof voice?.cancel!=='function'||typeof voice?.speak!=='function')throw Error('configuration');
 let epoch=0, busy=false, answer=null;
 function cancel(){epoch++;busy=false;answer=null;voice.cancel();show(null,'cancelled');}
 async function submit(reviewedText){
  if(busy||typeof reviewedText!=='string'||!reviewedText.trim()||reviewedText.length>1000)return false;
  busy=true;answer=null;voice.cancel();const id=++epoch;show(null,'pending');
  try{const reply=await invoke({version:'athena-omega-v1',operation:'dialogue',input:reviewedText.trim()});
   if(id!==epoch)return false;
   if(typeof reply!=='string'||!reply.trim()||reply.length>4000){show(null,'unavailable');return false;}
   answer=reply;show(answer,'ready');return true;
  }catch{if(id===epoch)show(null,'unavailable');return false;}
  finally{if(id===epoch)busy=false;}
 }
 function speak(){return answer!==null&&voice.speak(answer);}
 return Object.freeze({submit,speak,cancel});
}
