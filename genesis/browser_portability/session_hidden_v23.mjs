import {bindPageLifecycle} from './session_pagehide_v22.mjs';
// Conservative policy: no model retained when switching to a hidden tab.
export function bindHidden(controller,doc,win){
 const dispose=bindPageLifecycle(controller,doc,win);
 const hidden=()=>{if(doc.visibilityState==='hidden')controller.invalidate();};
 doc.addEventListener('visibilitychange',hidden);hidden();
 return ()=>{doc.removeEventListener('visibilitychange',hidden);dispose();};
}
