// Explicit lifecycle adapter; no hosted connection or credentials.
export function bindVisibility(controller,doc,win){
 let closed=false,busy=false,queued=false;
 async function check(){if(closed||doc.visibilityState!=='visible')return;if(busy){queued=true;return;}busy=true;try{await controller.revalidate();}finally{busy=false;if(queued&&!closed){queued=false;void check();}}}
 const wake=()=>{void check().catch(()=>{if(!closed)controller.invalidate();});};
 doc.addEventListener('visibilitychange',wake);win.addEventListener('pageshow',wake);
 return ()=>{closed=true;doc.removeEventListener('visibilitychange',wake);win.removeEventListener('pageshow',wake);};
}
