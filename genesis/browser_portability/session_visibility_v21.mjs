// Coalescing adapter; every retry handled, no unhandled promise rejection.
export function bindVisibility(controller,doc,win){
 let closed=false,busy=false,queued=false;
 async function check(){if(closed||doc.visibilityState!=='visible')return;if(busy){queued=true;return;}busy=true;
 try{await controller.revalidate();}catch{if(!closed)controller.invalidate();}
 finally{busy=false;if(queued&&!closed){queued=false;wake();}}}
 const wake=()=>{void check().catch(()=>{if(!closed){try{controller.invalidate();}catch{}}});};
 doc.addEventListener('visibilitychange',wake);win.addEventListener('pageshow',wake);
 return ()=>{closed=true;queued=false;doc.removeEventListener('visibilitychange',wake);win.removeEventListener('pageshow',wake);};
}
