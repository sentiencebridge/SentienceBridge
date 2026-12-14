const $=id=>document.getElementById(id),token=document.querySelector('meta[name="local-token"]').content;
async function send(id,out,build){const b=$(id);b.disabled=true;try{const r=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json','X-Local-Token':token},body:JSON.stringify(build())});const v=await r.json();$(out).textContent=JSON.stringify(v,null,2);}catch{$(out).textContent='Invalid input or local service unavailable.';}finally{b.disabled=false;}}
$('gen').onclick=()=>send('gen','gen-out',()=>({operation:'genesis',prompt:$('prompt').value}));
$('mem').onclick=()=>send('mem','mem-out',()=>({operation:'eden',initial:Number($('initial').value),updates:$('updates').value.trim()?$ ('updates').value.split(',').map(Number):[]}));
$('reason').onclick=()=>send('reason','reason-out',()=>({operation:'omega',observations:JSON.parse($('pairs').value),target:Number($('target').value)}));
$('conversation').onclick=()=>send('conversation','conversation-out',()=>({operation:'conversation',prompt:$('prompt').value,initial:Number($('initial').value),updates:$('updates').value.trim()?$('updates').value.split(',').map(Number):[]}));

$('memory-conversation').onclick=()=>send('memory-conversation','memory-conversation-out',()=>({operation:'memory_conversation',subject:$('memory-subject').value,initial:Number($('initial').value),updates:$('updates').value.trim()?$('updates').value.split(',').map(Number):[]}));

$('dialogue').onclick=()=>send('dialogue','dialogue-out',()=>({operation:'memory_dialogue',subject:$('memory-subject').value,initial:Number($('initial').value),turns:JSON.parse($('turns').value)}));
