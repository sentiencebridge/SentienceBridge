const $=id=>document.getElementById(id),token=document.querySelector('meta[name="local-token"]').content;
async function send(id,out,build){const b=$(id);b.disabled=true;try{const r=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json','X-Local-Token':token},body:JSON.stringify(build())});const v=await r.json();$(out).textContent=JSON.stringify(v,null,2);}catch{$(out).textContent='Invalid input or local service unavailable.';}finally{b.disabled=false;}}
$('gen').onclick=()=>send('gen','gen-out',()=>({operation:'genesis',prompt:$('prompt').value}));
$('mem').onclick=()=>send('mem','mem-out',()=>({operation:'eden',initial:Number($('initial').value),updates:$('updates').value.trim()?$ ('updates').value.split(',').map(Number):[]}));
$('reason').onclick=()=>send('reason','reason-out',()=>({operation:'omega',observations:JSON.parse($('pairs').value),target:Number($('target').value)}));
$('conversation').onclick=()=>send('conversation','conversation-out',()=>({operation:'conversation',prompt:$('prompt').value,initial:Number($('initial').value),updates:$('updates').value.trim()?$('updates').value.split(',').map(Number):[]}));

$('memory-conversation').onclick=()=>send('memory-conversation','memory-conversation-out',()=>({operation:'memory_conversation',subject:$('memory-subject').value,initial:Number($('initial').value),updates:$('updates').value.trim()?$('updates').value.split(',').map(Number):[]}));

$('dialogue').onclick=()=>send('dialogue','dialogue-out',()=>({operation:'memory_dialogue',subject:$('memory-subject').value,initial:Number($('initial').value),turns:JSON.parse($('turns').value)}));

// Session capability stays in module memory, never in DOM or persistent storage.
let multiSession=null,multiBusy=false;
async function multiAction(operation,turn){
 if(multiBusy)return;multiBusy=true;
 try{let data={operation};if(operation==='multi_open'){if(multiSession)return;data.initials={alder:0,birch:1}}else{if(!multiSession)return;data.session=multiSession;if(turn){data.subject=$('multi-subject').value;data.turn=turn}}
 const r=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json','X-Local-Token':document.querySelector('meta[name="local-token"]').content},body:JSON.stringify(data)}),v=await r.json();if(!r.ok){multiSession=null;$('multi-out').textContent='Request rejected; open a new session';return}
 if(operation==='multi_open'){multiSession=v.session;$('multi-out').textContent='Session opened'}else if(operation==='multi_close'){multiSession=null;$('multi-out').textContent='Session closed'}else $('multi-out').textContent=JSON.stringify(v,null,2);
 }catch{$('multi-out').textContent='Request failed'}finally{multiBusy=false}
}
$('multi-open').onclick=()=>multiAction('multi_open');$('multi-update').onclick=()=>multiAction('multi_turn',{update:Number($('multi-place').value)});$('multi-ask').onclick=()=>multiAction('multi_turn',{ask:'current'});$('multi-close').onclick=()=>multiAction('multi_close');

$('multi-joint').onclick=()=>multiAction('joint_recall');

$('multi-compare').onclick=()=>multiAction('compare_recall');
