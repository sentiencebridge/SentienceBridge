import {bindVisibility} from './session_visibility_v21.mjs';
// Invalidate local model state on pagehide, including bfcache. Reload must be explicit.
export function bindPageLifecycle(controller,doc,win){
 const dispose=bindVisibility(controller,doc,win);
 const hide=()=>controller.invalidate();
 win.addEventListener('pagehide',hide);
 return ()=>{win.removeEventListener('pagehide',hide);dispose();};
}
