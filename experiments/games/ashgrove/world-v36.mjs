import {questDialogue34} from './quest-dialogue-v34.mjs';
import {progressionV26,saveJournalV26,readJournalV26} from './progression-v26.mjs';
import {restorationQuest} from './restoration-v25.mjs';
import {wardQuest} from './ward-quest-v24.mjs';
import {achievementStore} from './achievements-v23.mjs';
import {supplyQuest} from './supply-quest-v22.mjs';
import {controller} from './controller-v5.mjs';
import {openNpc,createDialogueV21,journalV20,questObjectiveV21} from './npc-v21.mjs';
const npcDialogue=createDialogueV21();
import {propose,validate,describe} from './quest-director-v36.mjs';
import * as T from './vendor/three/three.module.js';
import {fresh,tick,attack,interact,craft,heal,nextWave,level,dist,STYLES,startDuel,leaveDuel,chooseClass,CLASSES,equipWeapon,WEAPONS,classAbility} from './engine-v36.mjs';
const view=document.querySelector('#view'),el=id=>document.getElementById(id);
let s=fresh(),keys=new Set(),destination=null,renderer;
try{renderer=new T.WebGLRenderer({antialias:true,alpha:false});}catch(e){el('status').textContent='WebGL 2 unavailable on this device.';throw e;}
renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.setSize(view.clientWidth,view.clientHeight);renderer.setClearColor(0x172b39);view.append(renderer.domElement);
const scene=new T.Scene();scene.fog=new T.Fog(0x172b39,32,77);
const camera=new T.PerspectiveCamera(46,view.clientWidth/view.clientHeight,.1,100);
scene.add(new T.HemisphereLight(0xd7edff,0x4f5930,2));const sun=new T.DirectionalLight(0xffdea3,2.4);sun.position.set(8,18,-7);scene.add(sun);
const mat=c=>new T.MeshStandardMaterial({color:c,flatShading:true,roughness:.9});
const ground=new T.Mesh(new T.PlaneGeometry(60,60,20,20),mat(0x47634b));ground.rotation.x=-Math.PI/2;scene.add(ground);
const path=new T.Mesh(new T.PlaneGeometry(5,60),mat(0x887658));path.rotation.x=-Math.PI/2;path.position.y=.015;scene.add(path);
const ring=new T.Mesh(new T.RingGeometry(1.9,2,40),new T.MeshBasicMaterial({color:0xffce63,side:T.DoubleSide,transparent:true,opacity:.75}));ring.rotation.x=-Math.PI/2;ring.position.y=.05;scene.add(ring);
const mesh=(g,c,x,y,z,group=scene)=>{const m=new T.Mesh(g,mat(c));m.position.set(x,y,z);group.add(m);return m;};
function actor(color){const g=new T.Group();const body=mesh(new T.BoxGeometry(.65,1.1,.5),color,0,.9,0,g);mesh(new T.IcosahedronGeometry(.32,0),0xc5b38a,0,1.65,0,g);mesh(new T.BoxGeometry(.22,.55,.25),0x263940,-.2,.27,0,g);mesh(new T.BoxGeometry(.22,.55,.25),0x263940,.2,.27,0,g);scene.add(g);return {g,body};}
const player=actor(0x4b91b9),npc=actor(0xdfb95f);const hut=new T.Group();mesh(new T.BoxGeometry(3,2.5,3),0x80614d,0,1.25,0,hut);const roof=mesh(new T.ConeGeometry(2.4,1.6,4),0x753e37,0,3.1,0,hut);roof.rotation.y=Math.PI/4;hut.position.set(-4,0,-3);scene.add(hut);
const objects=new Map(),foes=new Map();let fx=[],worldEpoch=0;
function disposeGroup(g){scene.remove(g);g.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material){for(const m of Array.isArray(o.material)?o.material:[o.material])m.dispose();}});}
function resetWorld(){npcDialogue.reset();worldEpoch++;for(const a of [...objects.values(),...foes.values()]){disposeGroup(a.g??a);}for(const a of fx)disposeGroup(a.line);fx=[];objects.clear();foes.clear();for(const t of s.trees){const g=new T.Group();if(t.kind==='wood'){mesh(new T.CylinderGeometry(.12,.22,1.6,5),0x634932,0,.8,0,g);mesh(new T.ConeGeometry(.95,2.1,5),0x2a7756,0,2,0,g);}else mesh(new T.DodecahedronGeometry(.65,0),0x87939b,0,.48,0,g);g.position.set(t.x,0,t.z);scene.add(g);objects.set(t.id,g);}npc.g.position.set(s.npc.x,0,s.npc.z);}
resetWorld();
function strike(){const before=s.enemies.map(e=>e.hp);if(attack(s)){const e=s.enemies.find((e,i)=>e.hp<before[i]);if(e){const color={melee:0xffcf70,range:0x9effad,magic:0xb288ff}[s.player.style];const g=new T.BufferGeometry().setFromPoints([new T.Vector3(s.player.x,.9,s.player.z),new T.Vector3(e.x,1,e.z)]);const line=new T.Line(g,new T.LineBasicMaterial({color}));scene.add(line);fx.push({line,t:.15});}}}
function refresh(){const p=s.player;el('weapon-status').textContent='Equipped: '+p.weapons[p.style];el('class-ability').disabled=!p.classId||s.arena||s.ended||p.abilityCool>0;el('ability-status').textContent=p.summonTime>0?'Spectral skeleton active · '+Math.ceil(p.summonTime)+'s':p.abilityCool>0?'Ability cooldown '+Math.ceil(p.abilityCool)+'s':'Ability ready';el('class-status').textContent=p.classId?'Class: '+p.classId:'Class: Wanderer (choose a specialization)';el('class-select').disabled=Boolean(p.classId||s.arena||s.ended);el('class-choose').disabled=el('class-select').disabled;el('stats').textContent='HP '+Math.ceil(p.hp)+' / 100  •  Mana '+Math.floor(p.mana)+'  •  Stamina '+Math.floor(p.stamina)+'  •  Gold '+p.gold+'  •  Arrows '+p.arrows+'  •  Potions '+p.herbs;el('skills').textContent=Object.entries(p.xp).map(([k,x])=>k+' Lv '+level(x)+' ('+x+' XP)').join(' · ')+' | Wood '+p.wood+' Ore '+p.ore+' Gear +'+p.gear;el('exit-duel').disabled=!s.arena;el('status').textContent=s.arena?'Training arena · '+(s.ended?'Defeated':s.enemies.some(e=>e.hp>0)?'Rival active':'Rival defeated')+' · Return to grove when ready':s.ended?'Expedition ended':('Undead remaining: '+s.enemies.filter(e=>e.hp>0).length+' · Grove quest: '+s.npc.quest+' · Mira distance: '+dist(p,s.npc).toFixed(2));el('log').textContent=s.events.slice(-2).join(' | ');}
function select(style){s.player.style=style;for(const b of document.querySelectorAll('[data-style]'))b.setAttribute('aria-pressed',String(b.dataset.style===style));}
for(const b of document.querySelectorAll('[data-style]'))b.onclick=()=>select(b.dataset.style);
el('attack').onclick=strike;el('dodge').onclick=()=>tick(s,.05,{dodge:true,x:keys.has('left')?-1:keys.has('right')?1:0,z:keys.has('up')?-1:keys.has('down')?1:0});el('heal').onclick=()=>heal(s);el('interact').onclick=()=>interact(s);el('craft').onclick=()=>craft(s);el('wave').onclick=()=>nextWave(s);el('reset').onclick=()=>{s=fresh();destination=null;keys.clear();select('melee');resetWorld();refresh();};
const km={w:'up',a:'left',s:'down',d:'right',ArrowUp:'up',ArrowLeft:'left',ArrowDown:'down',ArrowRight:'right'};
window.addEventListener('keydown',e=>{if(e.target.matches('input,textarea,[contenteditable]')||e.target.tagName==='BUTTON'&&e.key===' ')return;if(km[e.key]){keys.add(km[e.key]);destination=null;e.preventDefault();}if(e.key===' '){keys.add('attack');e.preventDefault();}if(e.key==='Shift')keys.add('dodge');if(e.key.toLowerCase()==='e'&&!e.repeat)interact(s);});
window.addEventListener('keyup',e=>{keys.delete(km[e.key]);if(e.key===' ')keys.delete('attack');if(e.key==='Shift')keys.delete('dodge');});window.addEventListener('blur',()=>{keys.clear();destination=null;});
document.addEventListener('visibilitychange',()=>{keys.clear();destination=null;});
for(const b of document.querySelectorAll('[data-move]')){b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);keys.add(b.dataset.move);destination=null;};for(const event of ['pointerup','pointercancel','lostpointercapture'])b.addEventListener(event,()=>keys.delete(b.dataset.move));}
const ray=new T.Raycaster();renderer.domElement.addEventListener('pointerdown',e=>{const rect=renderer.domElement.getBoundingClientRect();ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,1-(e.clientY-rect.top)/rect.height*2),camera);const a=ray.intersectObject(ground);if(a.length)destination=a[0].point;});
new ResizeObserver(()=>{if(view.clientWidth&&view.clientHeight){renderer.setSize(view.clientWidth,view.clientHeight);camera.aspect=view.clientWidth/view.clientHeight;camera.updateProjectionMatrix();}}).observe(view);
let policy=null,busy=false,policyTime=0,policyCount=0;
const actions=['approach','strike','withdraw','guard'];
(async()=>{try{ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./vendor/ort/',location.href).href;policy=await ort.InferenceSession.create('./rival.onnx',{executionProviders:['wasm']});el('duel').disabled=false;el('neural').textContent='Local neural rival ready.';}catch{el('neural').textContent='Neural model unavailable; scripted gameplay remains available.';}})();
el('exit-duel').onclick=()=>{if(leaveDuel(s)){keys.clear();destination=null;select(s.player.style);resetWorld();refresh();el('neural').textContent='Local neural rival ready.';}};
el('duel').onclick=()=>{if(policy&&startDuel(s)){npcDialogue.reset();worldEpoch++;policyCount=0;el('neural').textContent='Neural rival active.';}};
async function rivalThink(){if(!policy||busy||s.ended)return;const current=s,epoch=worldEpoch,e=s.enemies.find(e=>e.kind==='rival'&&e.hp>0);if(!e)return;const p=s.player;busy=true;
 try{const obs=[Math.min(1,dist(e,p)/6),e.hp/e.max,p.hp/100,['melee','range','magic'].indexOf(p.style)/2,Number(e.cool>0),Number(p.dodge>0)];const out=await policy.run({observation:new ort.Tensor('float32',Float32Array.from(obs),[1,6])});const values=Array.from(out.logits.data);if(current!==s||epoch!==worldEpoch||!s.enemies.includes(e)||e.hp<=0||values.length!==4||!values.every(Number.isFinite))return;const act=actions[values.indexOf(Math.max(...values))];e.neural=act;policyCount++;el('neural').textContent='Neural decision '+policyCount+': '+act;}
 catch{e.neural=null;el('neural').textContent='Neural inference unavailable; scripted fallback.';}finally{busy=false;}}
let npcModel=null,npcBusy=false;
(async()=>{try{ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./vendor/ort/',location.href).href;npcModel=await openNpc(ort);el('npc-ask').disabled=false;el('npc-answer').textContent='Mira is ready to talk.';}catch{el('npc-answer').textContent='Genesis NPC model unavailable.';}})();
el('npc-ask').onclick=async()=>{if(!npcModel||npcBusy||s.arena||s.ended||dist(s.player,s.npc)>3){el('npc-answer').textContent='Approach Mira first.';return;}const current=s,epoch=worldEpoch,state=s.npc.quest,kills=s.player.kills,q=el('npc-question').value;npcBusy=true;el('npc-ask').disabled=true;try{const out=await npcDialogue.ask(ort,npcModel,{name:'mira',state,kills},q,epoch);if(current!==s||epoch!==worldEpoch||s.arena||s.ended||dist(s.player,s.npc)>3||state!==s.npc.quest||kills!==s.player.kills){el('npc-answer').textContent='The situation changed. Ask again.';return;}el('npc-answer').textContent=out?'Mira: '+out:'Mira cannot answer that yet.';}catch{el('npc-answer').textContent='Mira cannot answer that yet.';}finally{npcBusy=false;el('npc-ask').disabled=false;}};
const gamepad=controller();window.addEventListener('gamepaddisconnected',()=>gamepad.reset());let last=performance.now(),hud=0;
function frame(now){if(document.hidden){gamepad.reset();last=now;requestAnimationFrame(frame);return;}const dt=Math.min(.05,Math.max(.001,(now-last)/1000));last=now;let x=Number(keys.has('right'))-Number(keys.has('left')),z=Number(keys.has('down'))-Number(keys.has('up'));const pad=gamepad.read(navigator.getGamepads?.(),document.hasFocus()&&!document.activeElement?.matches('input,textarea,[contenteditable]'));if(pad.x||pad.z){x=pad.x;z=pad.z;destination=null;}if(pad.interact)interact(s);if(pad.heal)heal(s);if(pad.style){const styles=['melee','range','magic'];select(styles[(styles.indexOf(s.player.style)+pad.style+3)%3]);}if(destination&&!x&&!z){const dx=destination.x-s.player.x,dz=destination.z-s.player.z,d=Math.hypot(dx,dz);if(d<.3)destination=null;else{x=dx/d;z=dz/d;}}
 if(keys.has('attack')||pad.attack)strike();tick(s,dt,{x,z,dodge:keys.has('dodge')||pad.dodge});policyTime+=dt;if(policyTime>.2){policyTime=0;void rivalThink();}
 const p=s.player;player.g.position.set(p.x,0,p.z);if(x||z)player.g.rotation.y=Math.atan2(x,z);ring.position.set(p.x,.06,p.z);ring.scale.setScalar(STYLES[p.style].reach/2);
 for(const t of s.trees)objects.get(t.id).visible=t.stock>0;
 for(const [id,a] of foes){if(!s.enemies.some(e=>e.id===id)){disposeGroup(a.g);foes.delete(id);}}
 for(const e of s.enemies){let a=foes.get(e.id);if(!a){a=actor(e.kind==='brute'?0x6f536f:e.kind==='spitter'?0x99a04f:0x6e9465);if(e.kind==='brute')a.g.scale.setScalar(1.3);foes.set(e.id,a);}a.g.visible=e.hp>0;a.g.position.set(e.x,0,e.z);a.g.rotation.y=Math.atan2(p.x-e.x,p.z-e.z);a.body.material.emissive.setHex(e.wind>0?0xaa2510:e.flash>0?0xbb9922:0);}
 for(const a of fx)a.t-=dt;for(const a of fx.filter(a=>a.t<=0)){scene.remove(a.line);a.line.geometry.dispose();a.line.material.dispose();}fx=fx.filter(a=>a.t>0);
 camera.position.set(p.x+11,13,p.z+15);camera.lookAt(p.x,0,p.z);renderer.render(scene,camera);hud+=dt;if(hud>.1){refresh();hud=0;}requestAnimationFrame(frame);}
el('class-choose').onclick=()=>{chooseClass(s,el('class-select').value);refresh();};
el('weapon-equip').onclick=()=>{const ok=equipWeapon(s,el('weapon-select').value);if(ok)select(s.player.style);el('weapon-result').textContent=ok?'Weapon equipped.':'Weapon unavailable: train its combat skill first.';refresh();};el('class-ability').onclick=()=>{classAbility(s);refresh();};el('director-ask').onclick=()=>{const q=propose(s);el('director-result').textContent=q&&validate(s,q)?describe(q):'No new objective available.';};
refresh();requestAnimationFrame(frame);

const localJournal=journalV20(localStorage);function showJournal(){const rows=localJournal.read();el('journal').textContent=rows.length?rows.map(r=>r.question+' — '+r.answer).join('\\n'):'No saved notes.';}el('journal-save').onclick=()=>{localJournal.save(npcDialogue.history());showJournal();};el('journal-clear').onclick=()=>{localJournal.clear();showJournal();};showJournal();

el('quest-objective').onclick=()=>{el('quest-objective-result').textContent=questObjectiveV21(s.npc.quest,s.player.kills);};

el('supply-quest').onclick=()=>{el('supply-result').textContent=supplyQuest(s,'interact');};el('supply-status').onclick=()=>{el('supply-result').textContent=supplyQuest(s,'status');};

const ach=achievementStore(localStorage);function showAchievements(){el('achievement-result').textContent=ach.read().join(' · ')||'No saved achievements.';}el('achievement-save').onclick=()=>{ach.save(s);showAchievements();};el('achievement-clear').onclick=()=>{ach.clear();showAchievements();};showAchievements();

el('ward-quest').onclick=()=>{el('ward-result').textContent=wardQuest(s,'interact');};el('ward-status').onclick=()=>{el('ward-result').textContent=wardQuest(s,'status');};

el('restoration-quest').onclick=()=>{el('restoration-result').textContent=restorationQuest(s,'interact');};el('restoration-status').onclick=()=>{el('restoration-result').textContent=restorationQuest(s,'status');};

el('progression-status').onclick=()=>{const p=progressionV26(s);el('progression-result').textContent=p?p.completed+'/3 quests completed · '+p.next:'Progression unavailable.';};el('progression-save').onclick=()=>{const ok=saveJournalV26(s,localStorage),p=ok?readJournalV26(localStorage):null;el('progression-result').textContent=p?'Saved journal: '+p.completed+'/3 completed. Journal does not restore quest rewards.':'Could not save journal.';};

el('quest-help').onclick=()=>{const q=el('quest-help-question').value;el('quest-help-result').textContent=questDialogue34(s,q)??'Ask about supplies, remaining quests, the next restoration quest, material readiness, current materials, quest progress or total quest cost.';};
