import * as T from '/node_modules/three/build/three.module.js';
import {fresh,tick,attack,interact,craft,heal,nextWave,level,dist,STYLES} from './engine.mjs';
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
const objects=new Map(),foes=new Map();let fx=[];
function resetWorld(){for(const a of [...objects.values(),...foes.values()]){scene.remove(a.g??a);}objects.clear();foes.clear();for(const t of s.trees){const g=new T.Group();if(t.kind==='wood'){mesh(new T.CylinderGeometry(.12,.22,1.6,5),0x634932,0,.8,0,g);mesh(new T.ConeGeometry(.95,2.1,5),0x2a7756,0,2,0,g);}else mesh(new T.DodecahedronGeometry(.65,0),0x87939b,0,.48,0,g);g.position.set(t.x,0,t.z);scene.add(g);objects.set(t.id,g);}npc.g.position.set(s.npc.x,0,s.npc.z);}
resetWorld();
function strike(){const before=s.enemies.map(e=>e.hp);if(attack(s)){const e=s.enemies.find((e,i)=>e.hp<before[i]);if(e){const color={melee:0xffcf70,range:0x9effad,magic:0xb288ff}[s.player.style];const g=new T.BufferGeometry().setFromPoints([new T.Vector3(s.player.x,.9,s.player.z),new T.Vector3(e.x,1,e.z)]);const line=new T.Line(g,new T.LineBasicMaterial({color}));scene.add(line);fx.push({line,t:.15});}}}
function refresh(){const p=s.player;el('stats').textContent='HP '+Math.ceil(p.hp)+' / 100  •  Mana '+Math.floor(p.mana)+'  •  Stamina '+Math.floor(p.stamina)+'  •  Gold '+p.gold+'  •  Arrows '+p.arrows+'  •  Potions '+p.herbs;el('skills').textContent=Object.entries(p.xp).map(([k,x])=>k+' Lv '+level(x)+' ('+x+' XP)').join(' · ')+' | Wood '+p.wood+' Ore '+p.ore+' Gear +'+p.gear;el('status').textContent=s.ended?'Expedition ended':('Undead remaining: '+s.enemies.filter(e=>e.hp>0).length+' · Grove quest: '+s.npc.quest);el('log').textContent=s.events.slice(-2).join(' | ');}
function select(style){s.player.style=style;for(const b of document.querySelectorAll('[data-style]'))b.setAttribute('aria-pressed',String(b.dataset.style===style));}
for(const b of document.querySelectorAll('[data-style]'))b.onclick=()=>select(b.dataset.style);
el('attack').onclick=strike;el('dodge').onclick=()=>tick(s,.05,{dodge:true,x:keys.has('left')?-1:keys.has('right')?1:0,z:keys.has('up')?-1:keys.has('down')?1:0});el('heal').onclick=()=>heal(s);el('interact').onclick=()=>interact(s);el('craft').onclick=()=>craft(s);el('wave').onclick=()=>nextWave(s);el('reset').onclick=()=>{s=fresh();destination=null;keys.clear();select('melee');resetWorld();refresh();};
const km={w:'up',a:'left',s:'down',d:'right',ArrowUp:'up',ArrowLeft:'left',ArrowDown:'down',ArrowRight:'right'};
window.addEventListener('keydown',e=>{if(e.target.tagName==='BUTTON'&&e.key===' ')return;if(km[e.key]){keys.add(km[e.key]);destination=null;e.preventDefault();}if(e.key===' '){keys.add('attack');e.preventDefault();}if(e.key==='Shift')keys.add('dodge');if(e.key.toLowerCase()==='e'&&!e.repeat)interact(s);});
window.addEventListener('keyup',e=>{keys.delete(km[e.key]);if(e.key===' ')keys.delete('attack');if(e.key==='Shift')keys.delete('dodge');});window.addEventListener('blur',()=>keys.clear());
for(const b of document.querySelectorAll('[data-move]')){b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);keys.add(b.dataset.move);destination=null;};for(const event of ['pointerup','pointercancel','lostpointercapture'])b.addEventListener(event,()=>keys.delete(b.dataset.move));}
const ray=new T.Raycaster();renderer.domElement.addEventListener('pointerdown',e=>{const rect=renderer.domElement.getBoundingClientRect();ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,1-(e.clientY-rect.top)/rect.height*2),camera);const a=ray.intersectObject(ground);if(a.length)destination=a[0].point;});
new ResizeObserver(()=>{if(view.clientWidth&&view.clientHeight){renderer.setSize(view.clientWidth,view.clientHeight);camera.aspect=view.clientWidth/view.clientHeight;camera.updateProjectionMatrix();}}).observe(view);
let last=performance.now(),hud=0;
function frame(now){const dt=Math.min(.05,Math.max(.001,(now-last)/1000));last=now;let x=Number(keys.has('right'))-Number(keys.has('left')),z=Number(keys.has('down'))-Number(keys.has('up'));if(destination&&!x&&!z){const dx=destination.x-s.player.x,dz=destination.z-s.player.z,d=Math.hypot(dx,dz);if(d<.3)destination=null;else{x=dx/d;z=dz/d;}}
 if(keys.has('attack'))strike();tick(s,dt,{x,z,dodge:keys.has('dodge')});
 const p=s.player;player.g.position.set(p.x,0,p.z);if(x||z)player.g.rotation.y=Math.atan2(x,z);ring.position.set(p.x,.06,p.z);ring.scale.setScalar(STYLES[p.style].reach/2);
 for(const t of s.trees)objects.get(t.id).visible=t.stock>0;
 for(const e of s.enemies){let a=foes.get(e.id);if(!a){a=actor(e.kind==='brute'?0x6f536f:e.kind==='spitter'?0x99a04f:0x6e9465);if(e.kind==='brute')a.g.scale.setScalar(1.3);foes.set(e.id,a);}a.g.visible=e.hp>0;a.g.position.set(e.x,0,e.z);a.g.rotation.y=Math.atan2(p.x-e.x,p.z-e.z);a.body.material.emissive.setHex(e.wind>0?0xaa2510:e.flash>0?0xbb9922:0);}
 for(const a of fx)a.t-=dt;for(const a of fx.filter(a=>a.t<=0)){scene.remove(a.line);a.line.geometry.dispose();a.line.material.dispose();}fx=fx.filter(a=>a.t>0);
 camera.position.set(p.x+11,13,p.z+15);camera.lookAt(p.x,0,p.z);renderer.render(scene,camera);hud+=dt;if(hud>.1){refresh();hud=0;}requestAnimationFrame(frame);}
refresh();requestAnimationFrame(frame);
