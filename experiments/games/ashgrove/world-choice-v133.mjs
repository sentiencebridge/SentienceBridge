import {makeArt} from './visual-art-v113.mjs';
import {grovePattern} from './grove-pattern-v107.mjs';
import {FLOOR,walls,chamber} from './crypt-v83.mjs';
import {guideTo as routeHint} from './expedition-guide-v101.mjs';
import {chooseExpedition,expeditionStatus,claimExpedition,expeditionJournal,expeditionEpilogue,explorationHint,nextExpedition,frontierStatus,acceptFrontier,claimFrontier,trailStatus,finishTrail} from './expedition-choice-v68.mjs';
import {miraAdvice} from './mira-advice-v58.mjs';
import {reflectMira} from './mira-reflection-v102.mjs';
import {askEpisode as askMira} from './mira-episodic-v105.mjs';
import {relationship,chooseConversation,saveRelationship,resumeRelationship} from './relationship-v57.mjs';
import {campaign,campaignSummary,campRest} from './campaign-v56.mjs';
import {saveCheckpoint,resumeCheckpoint} from './checkpoint-v106.mjs';
import {questDialogue34} from './quest-dialogue-v34.mjs';
import {progressionV26,saveJournalV26,readJournalV26} from './progression-v26.mjs';
import {restorationQuest} from './restoration-v25.mjs';
import {wardQuest} from './ward-quest-v24.mjs';
import {achievementStore} from './achievements-v23.mjs';
import {supplyQuest} from './supply-quest-v22.mjs';
import {controller} from './controller-v5.mjs';
import {openNpc,createDialogueV21,journalV20,questObjectiveV21} from './npc-v21.mjs';
const npcDialogue=createDialogueV21();
import {createLearner} from './learned-director-v39.mjs';
import {episodes} from './quest-episodes-v39.mjs';
const learner=createLearner(localStorage),journal39=episodes(localStorage);
import {propose,validate,describe,accept,status as directorStatus,claim} from './quest-director-v37.mjs';
import * as T from './vendor/three/three.module.js';
import {fresh,tick,attack,interact,craft,heal,nextWave,level,dist,STYLES,startDuel,leaveDuel,chooseClass,CLASSES,equipWeapon,WEAPONS,classAbility,profession,refineWeapon,LANDMARKS,explore,trade,BOUNTIES,bountyProgress,claimBounty,requestAttack,flushAttack,cancelAttack,combatReport,startBoss,adaptRival,enemyTelegraph,setAim,setElement,aimState,equipmentRarity,RARITY,talentOptions,learnTalent,startCrypt} from './engine-combat-v99.mjs';
const view=document.querySelector('#view'),el=id=>document.getElementById(id);
let s=fresh(),keys=new Set(),destination=null,renderer;
try{renderer=new T.WebGLRenderer({antialias:true,alpha:false});}catch(e){el('status').textContent='WebGL 2 unavailable on this device.';throw e;}
renderer.setPixelRatio(Math.min(devicePixelRatio,view.clientWidth<600?1:1.25));renderer.setSize(view.clientWidth,view.clientHeight);renderer.setClearColor(0x283a51);renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.18;view.append(renderer.domElement);
const scene=new T.Scene();scene.fog=new T.Fog(0x283c3b,18,48);
const camera=new T.PerspectiveCamera(46,view.clientWidth/view.clientHeight,.1,100);
scene.add(new T.HemisphereLight(0x91bde8,0x65516b,.74));const sun=new T.DirectionalLight(0x86baff,1.85);sun.position.set(-9,15,-8);scene.add(sun);const art=makeArt(T);
const mat=c=>new T.MeshStandardMaterial({color:c,flatShading:true,roughness:.9});
const ground=new T.Mesh(new T.PlaneGeometry(60,60,20,20),new T.MeshStandardMaterial({color:0xffffff,map:art.grass,roughness:1}));ground.rotation.x=-Math.PI/2;scene.add(ground);
const path=new T.Mesh(new T.PlaneGeometry(5,60),new T.MeshStandardMaterial({color:0xffffff,map:art.path,roughness:1}));path.rotation.x=-Math.PI/2;path.position.y=.015;scene.add(path);const dressing=art.foliage(scene);
const ring=new T.Mesh(new T.RingGeometry(1.9,2,40),new T.MeshBasicMaterial({color:0xffce63,side:T.DoubleSide,transparent:true,opacity:.75}));ring.rotation.x=-Math.PI/2;ring.position.y=.05;scene.add(ring);
const mesh=(g,c,x,y,z,group=scene)=>{const m=new T.Mesh(g,mat(c));m.position.set(x,y,z);group.add(m);return m;};
function actor(color,kind='human'){const g=new T.Group();art.shadow(g,.66);
 const torso=new T.Group();g.add(torso);
 const body=mesh(new T.CylinderGeometry(.29,.35,.77,10),color,0,1,0,torso);
 const detail=new T.Group();torso.add(detail);
 mesh(new T.BoxGeometry(.53,.14,.43),0x584332,0,.65,0,detail);mesh(new T.BoxGeometry(.15,.15,.055),0xc3a16a,0,.66,.24,detail);
 const undead=kind!=='human';const skin=undead?0x9fba85:0xc9ab86;
 mesh(new T.SphereGeometry(.235,12,8),skin,0,1.58,0,detail);
 mesh(new T.SphereGeometry(.25,8,5,0,Math.PI*2,0,Math.PI*.58),undead?0x353d31:0x3b352b,0,1.63,0,detail);
 for(const side of [-1,1])mesh(new T.BoxGeometry(.048,.038,.035),undead?0xb5d978:0x29271e,side*.082,1.6,.22,detail);
 const cloak=mesh(new T.BoxGeometry(.67,.89,.075),undead?0x54463c:0x35404a,0,.99,-.26,detail);cloak.rotation.x=-.12;
 // Armor plates, layered tabard, belt pouches and a raised collar. Geometry batched with torso details.
 const metal=undead?0x756c4d:0x9eacac;
 for(const side of [-1,1]){
  const breast=mesh(new T.BoxGeometry(.22,.40,.095),metal,side*.125,1.11,.25,detail);breast.rotation.y=side*.14;
  mesh(new T.BoxGeometry(.15,.20,.15),0x59412d,side*.28,.66,.15,detail);
  mesh(new T.BoxGeometry(.035,.34,.045),0xc8a96b,side*.10,.92,.31,detail);
 }
 mesh(new T.BoxGeometry(.17,.25,.035),undead?0x633e36:0x34577a,0,.86,.315,detail);
 mesh(new T.CylinderGeometry(.25,.29,.11,10),0x686d68,0,1.39,0,detail);
 if(undead){mesh(new T.BoxGeometry(.15,.055,.045),0x594e35,0,1.48,.22,detail);}
 // Scalloped mantle and ridged hood.
 for(let i=-3;i<=3;i++){
  const hem=mesh(new T.BoxGeometry(.112,1.08-Math.abs(i)*.08,.09),undead?0x372936:i%2?0x771c34:0x9e3243,i*.093,.88,-.34+.012*i*i,detail)
  hem.rotation.x=-.24;hem.rotation.z=i*.042
 }
 mesh(new T.SphereGeometry(.293,10,7,0,Math.PI*2,0,1.72),undead?0x352c39:0x455a79,0,1.64,-.022,detail)
 mesh(new T.CylinderGeometry(.295,.297,.044,10),undead?0x735442:0xe0ae55,0,1.62,-.022,detail)
 for(const side of [-1,1]){
  const horn=mesh(new T.ConeGeometry(.074,.34,6),undead?0xa09a83:0xd6ad63,.22*side,1.86,0,detail)
  horn.rotation.z=-.55*side
 }
 const limbs=[];
 for(const side of [-1,1]){
  const shoulder=new T.Group();shoulder.position.set(side*.33,1.26,0);torso.add(shoulder);
  mesh(new T.SphereGeometry(.17,6,4),undead?0x72684d:0x9a927a,0,0,0,shoulder);
  mesh(new T.CapsuleGeometry(.115,.32,2,6),color,0,-.23,0,shoulder);
  mesh(new T.CylinderGeometry(.125,.135,.17,8),metal,0,-.34,0,shoulder);mesh(new T.BoxGeometry(.19,.19,.20),skin,0,-.45,0,shoulder);art.bake(shoulder);
  const hip=new T.Group();hip.position.set(side*.16,.63,0);g.add(hip);
  mesh(new T.CapsuleGeometry(.115,.33,2,6),0x343835,0,-.28,0,hip);mesh(new T.BoxGeometry(.19,.24,.13),metal,0,-.25,.10,hip);mesh(new T.BoxGeometry(.24,.18,.35),0x49372d,0,-.51,.06,hip);art.bake(hip);
  limbs.push({side,shoulder,hip});
 }
 art.bake(detail);scene.add(g);return {g,body,limbs,torso,lastX:null,lastZ:null,phase:0};
}
function animateActor(a,x,z,dt){
 if(!a.limbs)return false;
 const d=a.lastX===null?0:Math.hypot(x-a.lastX,z-a.lastZ);a.lastX=x;a.lastZ=z;
 const moving=!reduceMotion&&d>.001&&d<1; a.phase+=moving?d*5.5:0;
 for(const l of a.limbs){const angle=moving?Math.sin(a.phase)*l.side*.47:0;l.hip.rotation.x=angle;l.shoulder.rotation.x=-angle*.65}
 a.torso.position.y=moving?Math.abs(Math.sin(a.phase))*.055:0;
 return moving;
}
function wardenActor(){
 const g=new T.Group();art.shadow(g,1.0);
 const body=mesh(new T.DodecahedronGeometry(.60,0),0x554b3b,0,1.12,0,g);body.scale.set(.82,1.12,.68);
 const skull=mesh(new T.IcosahedronGeometry(.31,0),0x736d4c,0,1.92,.06,g);skull.scale.set(.9,1.18,.85);
 for(const side of [-1,1]){
  const eye=mesh(new T.SphereGeometry(.065,6,4),0xd3f09a,side*.105,1.96,.30,g);eye.material.emissive.setHex(0x7fda33);eye.material.emissiveIntensity=1.5;
  const arm=mesh(new T.CylinderGeometry(.17,.25,.98,6),0x62573e,side*.63,.96,0,g);arm.rotation.z=side*.27;
  const shoulder=mesh(new T.DodecahedronGeometry(.34,0),0x536b3e,side*.53,1.53,0,g);shoulder.scale.set(1.3,.75,1);
  for(let i=0;i<3;i++){const thorn=mesh(new T.ConeGeometry(.11,.57+i*.09,5),0x9a9560,side*(.24+i*.17),1.93+i*.11,-.12,g);thorn.rotation.z=-side*(.40+i*.24)}
  const leg=mesh(new T.CylinderGeometry(.19,.24,.78,6),0x514935,side*.23,.36,0,g);leg.rotation.z=side*.13;mesh(new T.BoxGeometry(.36,.17,.45),0x4c4736,side*.28,.1,.10,g);
 }
 const core=mesh(new T.OctahedronGeometry(.20),0xb6d985,0,1.12,.45,g);core.material.emissive.setHex(0x70a84a);core.material.emissiveIntensity=.8;
 scene.add(g);return {g,body};
}
const player=actor(0x4b91b9),npc=actor(0xdfb95f);const weaponPivot=new T.Group();weaponPivot.position.set(.45,1.05,0);player.g.add(weaponPivot);const blade=mesh(new T.BoxGeometry(.12,.85,.12),0xc6c9bc,0,.45,0,weaponPivot);mesh(new T.BoxGeometry(.32,.09,.13),0x94734d,0,.05,0,weaponPivot);let swing=0;const hut=new T.Group();mesh(new T.BoxGeometry(3,2.5,3),0x80614d,0,1.25,0,hut);const roof=mesh(new T.ConeGeometry(2.4,1.6,4),0x753e37,0,3.1,0,hut);roof.rotation.y=Math.PI/4;hut.position.set(-4,0,-3);scene.add(hut);
// Timber cottage and warm window details.
mesh(new T.BoxGeometry(.85,1.65,.08),0x3d291b,0,.83,1.52,hut);
for(const x of [-.96,.96]){const pane=mesh(new T.BoxGeometry(.47,.56,.075),0xf1bb68,x,1.48,1.53,hut);pane.material.emissive.setHex(0x996326);pane.material.emissiveIntensity=.7;mesh(new T.BoxGeometry(.055,.57,.09),0x59412c,x,1.48,1.58,hut);}
for(const x of [-1.44,1.44])mesh(new T.BoxGeometry(.14,2.5,.14),0x473025,x,1.25,1.54,hut);
mesh(new T.BoxGeometry(3.05,.13,.14),0x493328,0,2.1,1.54,hut);mesh(new T.BoxGeometry(.55,1.5,.55),0x6e6255,.95,3.1,-.65,hut);
// Carved timber roof ribs and a small stone doorstep.
for(const x of [-1.2,0,1.2])mesh(new T.BoxGeometry(.07,.45,3.05),0x614133,x,2.82,0,hut);
mesh(new T.BoxGeometry(1.1,.14,.7),0x79776c,0,.07,1.8,hut);
// Cottage foundation, door lintel and additional timber framing.
for(const side of [-1,1]){mesh(new T.BoxGeometry(.11,2.3,.10),0x4d3525,side*1.15,1.23,1.56,hut);const brace=mesh(new T.BoxGeometry(.12,1.35,.10),0x5d432e,side*.98,1.10,1.57,hut);brace.rotation.z=side*.7;}
mesh(new T.BoxGeometry(3.25,.23,3.25),0x66645c,0,.115,0,hut);
mesh(new T.BoxGeometry(1.15,.17,.16),0x66513b,0,1.79,1.64,hut);
art.shadow(hut,2.7);
const groveProps=new T.Group();scene.add(groveProps);
const pondMesh=mesh(new T.CylinderGeometry(1.7,1.7,.06,40),0x3d777d,5,.03,4,groveProps);pondMesh.material.roughness=.23;pondMesh.material.metalness=.16;
for(let i=0;i<17;i++){const a=i*Math.PI*2/17,r=1.75+.13*Math.sin(i*7);const m=mesh(new T.DodecahedronGeometry(.23+(i%4)*.03,0),0x777e70,5+Math.cos(a)*r,.12,4+Math.sin(a)*r,groveProps);m.scale.set(1,.65,.9)}
for(let i=0;i<3;i++){const ripple=new T.Mesh(new T.RingGeometry(.45+i*.42,.47+i*.42,40),new T.MeshBasicMaterial({color:0x92c1bc,transparent:true,opacity:.27,side:T.DoubleSide}));ripple.rotation.x=-Math.PI/2;ripple.position.set(5,.071+i*.001,4);groveProps.add(ripple)}
for(let i=0;i<9;i++){const a=i*Math.PI*2/9;mesh(new T.DodecahedronGeometry(.22,0),0x797367,-3+Math.cos(a)*.65,.13,2+Math.sin(a)*.65,groveProps)}
for(let i=0;i<3;i++){const log=mesh(new T.CylinderGeometry(.105,.13,1.05,7),0x61442d,-3,.12+i*.055,2,groveProps);log.rotation.z=Math.PI/2;log.rotation.y=i*1.1}
const fire=mesh(new T.ConeGeometry(.31,.82,7),0xffb34f,-3,.5,2,groveProps);fire.material.emissive.setHex(0xff6d16);fire.material.emissiveIntensity=.9;
mesh(new T.BoxGeometry(2,.08,1.6),0x73573d,-5,.04,3,groveProps);
for(let i=0;i<5;i++){const a=mesh(new T.BoxGeometry(1.9,.12,.085),0x59432b,-5,.1,2.36+i*.32,groveProps)}
for(const [x,z] of [[-2.8,-.5],[2.8,-4],[2.8,7]]){mesh(new T.CylinderGeometry(.08,.12,1.9,6),0x584631,x,.95,z,groveProps);const lamp=mesh(new T.BoxGeometry(.27,.37,.27),0xffd28c,x,1.85,z,groveProps);lamp.material.emissive.setHex(0xe6a34e);lamp.material.emissiveIntensity=.8;mesh(new T.ConeGeometry(.24,.25,4),0x554738,x,2.15,z,groveProps);}

const cryptScene=new T.Group();scene.add(cryptScene);cryptScene.visible=false;
// Batch static geometry by orientation, maintaining the existing collision mask.
const tileBatch=new T.InstancedMesh(new T.BoxGeometry(.98,.12,.98),new T.MeshStandardMaterial({map:art.stone,roughness:1}),FLOOR.length);
const tileMatrix=new T.Matrix4();FLOOR.forEach(([x,z],i)=>{tileMatrix.makeTranslation(x,-.02,z);tileBatch.setMatrixAt(i,tileMatrix);tileBatch.setColorAt(i,new T.Color((x+z)%2?0xb1b7b0:0x929c94))});tileBatch.instanceMatrix.needsUpdate=true;tileBatch.instanceColor.needsUpdate=true;cryptScene.add(tileBatch);
// Purely decorative crypt art. Fixtures are kept off the navigable path center.
const cryptDecor=new T.Group();cryptScene.add(cryptDecor);
const floorKeys=new Set(FLOOR.map(([x,z])=>x+','+z));
const nearWall=FLOOR.filter(([x,z])=>[[1,0],[-1,0],[0,1],[0,-1]].some(([dx,dz])=>!floorKeys.has((x+dx)+','+(z+dz))));
for(let i=0;i<nearWall.length;i+=7){
 const [x,z]=nearWall[i];const wallDir=[[1,0],[-1,0],[0,1],[0,-1]].find(([dx,dz])=>!floorKeys.has((x+dx)+','+(z+dz)));
 const ax=x+wallDir[0]*.31,az=z+wallDir[1]*.31;
 const stone=mesh(new T.DodecahedronGeometry(.17,0),0x7b7667,ax,.11,az,cryptDecor);stone.scale.set(1,.6,.8);stone.rotation.y=i*.69;
 if(i%21===0){const urn=mesh(new T.CylinderGeometry(.17,.24,.43,8),0x8a6850,ax,.24,az,cryptDecor);mesh(new T.CylinderGeometry(.12,.13,.07,8),0x4a3e33,ax,.49,az,cryptDecor);}
}
for(const [x,z] of FLOOR.filter(([x,z])=>x%4===0&&z%4===0)){
 const inlay=mesh(new T.RingGeometry(.25,.30,8),0x9d8354,x,.051,z,cryptDecor);inlay.rotation.x=-Math.PI/2;
}
art.bake(cryptDecor);
const boundary=walls();
for(const vertical of [true,false]){const entries=boundary.filter(a=>a.vertical===vertical);const batch=new T.InstancedMesh(new T.BoxGeometry(vertical?.22:1.1,1.65,vertical?1.1:.22),new T.MeshStandardMaterial({map:art.stone,color:0xb0a492,roughness:1}),entries.length);entries.forEach((a,i)=>{tileMatrix.makeTranslation(a.x,.78,a.z);batch.setMatrixAt(i,tileMatrix)});batch.instanceMatrix.needsUpdate=true;cryptScene.add(batch)}
for(const [x,z] of [[-13,-12],[-1,-3],[12,12]]){mesh(new T.CylinderGeometry(.12,.18,1.3,6),0x716149,x,.65,z,cryptScene);const flame=mesh(new T.OctahedronGeometry(.28),0xffae4b,x,1.5,z,cryptScene);flame.material.emissive.setHex(0xff7420);flame.material.emissiveIntensity=1.4;const lamp=new T.PointLight(0xffa34f,22,8,2);lamp.position.set(x,1.8,z);cryptScene.add(lamp)}
// Crypt-only decoration uses wall coordinates; no collision or path changes.
for(const vertical of [true,false]){
 const entries=boundary.filter(a=>a.vertical===vertical);
 const top=new T.InstancedMesh(new T.BoxGeometry(vertical?.31:1.1,.17,vertical?1.1:.31),new T.MeshStandardMaterial({color:0x7a786a,roughness:1}),entries.length);
 entries.forEach((a,i)=>{tileMatrix.makeTranslation(a.x,1.64,a.z);top.setMatrixAt(i,tileMatrix)});top.instanceMatrix.needsUpdate=true;cryptScene.add(top);
 const pilasters=entries.filter((a,i)=>i%5===0);
 const columns=new T.InstancedMesh(new T.BoxGeometry(.36,1.7,.36),new T.MeshStandardMaterial({color:0x646359,roughness:1}),pilasters.length);
 pilasters.forEach((a,i)=>{tileMatrix.makeTranslation(a.x,.84,a.z);columns.setMatrixAt(i,tileMatrix)});columns.instanceMatrix.needsUpdate=true;cryptScene.add(columns);
}
// Dusk lighting and fixed decorative batches. No game-state writes.
const haloCanvas=document.createElement('canvas');haloCanvas.width=haloCanvas.height=128;
const ctx119=haloCanvas.getContext('2d'),fade=ctx119.createRadialGradient(64,64,0,64,64,64);
for(const [r,a] of [[0,1],[.09,.72],[.26,.28],[.55,.08],[1,0]])fade.addColorStop(r,'rgba(255,255,255,'+a+')');
ctx119.fillStyle=fade;ctx119.fillRect(0,0,128,128);
const bloom=new T.CanvasTexture(haloCanvas);
function glow119(parent,x,y,z,c,size,power){
 const sprite=new T.Sprite(new T.SpriteMaterial({map:bloom,color:c,transparent:true,opacity:.78,blending:T.AdditiveBlending,depthWrite:false}));
 sprite.scale.set(size,size,1);sprite.position.set(x,y,z);parent.add(sprite);
 if(power){const light=new T.PointLight(c,power,7,1.7);light.position.set(x,y+.18,z);parent.add(light)}
}
for(const [x,z] of [[-2.8,-.5],[2.8,-4],[2.8,7]])glow119(groveProps,x,1.9,z,0xff9b39,3.6,13)
glow119(groveProps,-3,.76,2,0xff6317,5,24)
for(const x of [-.96,.96])glow119(hut,x,1.5,1.65,0xff8126,2,0)
const sculpt=new T.Group();groveProps.add(sculpt)
const vault=new T.Group();cryptScene.add(vault)
function shrine119(group,x,z,h){
 for(const side of [-1,1]){
  const dx=x+side*1.5
  for(let j=0;j<7;j++)mesh(new T.CylinderGeometry(.27,.32,h/7,8),j%2?0x4e515d:0x65616a,dx,(j+.5)*h/7,z,group)
  for(const y of [.22,h-.18,h])mesh(new T.BoxGeometry(.81,.19,.82),0x8d7961,dx,y,z,group)
  mesh(new T.ConeGeometry(.4,1.4,6),0x383144,dx,h+.7,z,group)
  for(let j=0;j<9;j++){
   const a=(j+.5)*Math.PI/18
   const block=mesh(new T.BoxGeometry(.32,.46,.5),j%2?0x8b8282:0x666371,x+side*1.5*Math.cos(a),h+1.5*Math.sin(a),z,group)
   block.rotation.z=-side*(Math.PI/2-a)
  }
 }
 mesh(new T.OctahedronGeometry(.34),0xcf9b45,x,h+1.52,z,group)
}
shrine119(sculpt,0,-8,2.9);shrine119(vault,-10,-13,2.3);shrine119(vault,0,-4,2.3);shrine119(vault,10,4,2.3)
for(const [x,z] of [[-10,-13],[0,-4],[10,4]]){
 glow119(cryptScene,x,3.6,z,0x47e2ff,4,24)
 glow119(cryptScene,x-3,1.45,z+4,0xff6a19,4,22)
 for(let j=0;j<5;j++)mesh(new T.CylinderGeometry(.44-j*.06,.5-j*.06,.31,8),0x8a766b,x-3,.155+j*.31,z+4,vault)
 mesh(new T.OctahedronGeometry(.28),0xff9c43,x-3,1.65,z+4,vault)
}
let seed119=83;const random119=()=>((seed119=Math.imul(seed119,1664525)+1013904223>>>0)/4294967296)
for(let i=0;i<390;i++){
 const side=i%2?1:-1,z=random119()*34-17,x=side*(1.99+random119()*.94+.18*Math.sin(z))
 const stone=mesh(new T.DodecahedronGeometry(.08+random119()*.24),i%3?0x484848:0x686464,x,.01,z,sculpt)
 stone.scale.y=.19;stone.rotation.y=i
}
for(let i=0;i<110;i++){
 const x=(random119()-.5)*4.1,z=random119()*32-16
 const slab=mesh(new T.CylinderGeometry(.34,.39,.052,6),i%2?0x79746e:0x71695f,x,.016,z,sculpt)
 slab.scale.set(.8+random119(),1,.5+random119()*.6);slab.rotation.y=i
}
art.bake(sculpt);art.bake(vault)
const sparks=new T.BufferGeometry(),pts=[];
for(let i=0;i<240;i++)pts.push(random119()*26-13,random119()*3.4,random119()*26-13)
sparks.setAttribute('position',new T.Float32BufferAttribute(pts,3))
const motes=new T.Points(sparks,new T.PointsMaterial({map:bloom,color:0xffbd66,size:.19,transparent:true,depthWrite:false,blending:T.AdditiveBlending}))
groveProps.add(motes)
// V121 atmospheric ground mist: batched translucent wisps, visual only.
const mist=new T.Group();groveProps.add(mist);
const mistMat=new T.MeshBasicMaterial({color:0x99b6c9,transparent:true,opacity:.075,depthWrite:false,side:T.DoubleSide});
const mistGeo=new T.PlaneGeometry(4,1.1);
const mistInstances=new T.InstancedMesh(mistGeo,mistMat,18),mistTransform=new T.Object3D();
for(let i=0;i<18;i++){mistTransform.position.set((i*7%31)-15,.28+(i%3)*.12,(i*11%31)-15);mistTransform.rotation.y=i*1.17;mistTransform.updateMatrix();mistInstances.setMatrixAt(i,mistTransform.matrix)}
mistInstances.instanceMatrix.needsUpdate=true;mist.add(mistInstances);
view.dataset.atmosphericWisps=String(mistInstances.count);view.dataset.mistBatches=String(mist.children.length);
const fill119=new T.PointLight(0x96dcff,6,5);scene.add(fill119)
view.style.boxShadow='0 0 0 1px #8a693f'
const shade119=document.createElement('div');shade119.style.cssText='position:absolute;inset:0;pointer-events:none;background:radial-gradient(ellipse at center,transparent 42%,rgba(3,4,16,.52) 105%)';view.append(shade119)
let previousScene=null;
function dungeonView(){const active=!!s.crypt;if(previousScene!==active){previousScene=active;renderer.setClearColor(active?0x202022:0x283c3b);scene.fog.color.setHex(active?0x121529:0x303e56);scene.fog.near=active?13:12;scene.fog.far=active?32:36;}dressing.visible=!active&&!s.arena;groveProps.visible=!active;const terrainMap=active?null:art.grass;if(ground.material.map!==terrainMap){ground.material.map=terrainMap;ground.material.needsUpdate=true;}el('route-hint').disabled=!active;el('guide-destination').disabled=!active;if(!active)el('route-hint-result').textContent='Enter the crypt to request a route.';cryptScene.visible=active;ground.material.color.setHex(active?0x20242b:0xffffff);path.visible=!active;hut.visible=!active;npc.g.visible=!active;for(const a of objects.values())(a.g??a).visible=!active;el('crypt-map').textContent=active?chamber(s.player)+' · Three connected chambers':'The grove';el('crypt-map').dataset.active=String(active);el('crypt-navigation').textContent=active?'Enemy route updates: '+s.enemies.reduce((n,e)=>n+(e.pathSteps??0),0):'Navigation inactive';el('crypt-navigation').dataset.steps=String(active?s.enemies.reduce((n,e)=>n+(e.pathSteps??0),0):0)}
// Decorative landmark architecture remains after discovery; only the beacon disappears.
const landmarkMeshes=LANDMARKS.map(q=>{
 const g=new T.Group(),architecture=new T.Group();g.add(architecture);art.shadow(architecture,2.4);
 if(q.id==='old_shrine'){
  for(let j=0;j<3;j++)mesh(new T.BoxGeometry(3.1-j*.48,.20,2.8-j*.45),[0x535953,0x666b61,0x777a6a][j],0,.1+j*.2,0,architecture);
  for(const x of [-1.12,1.12]){mesh(new T.BoxGeometry(.40,2.1,.42),0x767e70,x,1.55,-.65,architecture);mesh(new T.BoxGeometry(.58,.23,.60),0x95998a,x,2.62,-.65,architecture)}
  mesh(new T.BoxGeometry(2.85,.36,.65),0x75786d,0,2.88,-.65,architecture);
  mesh(new T.CylinderGeometry(.36,.52,.78,8),0x5c6559,0,.90,.30,architecture);
  mesh(new T.BoxGeometry(.9,.13,.75),0xa19d83,0,1.36,.3,architecture);
 }else if(q.id==='fallen_watchtower'){
  for(let j=0;j<3;j++){const height=1.2+j*.75;mesh(new T.BoxGeometry(.55,height,2.8),0x717467,-1.2,height/2,j*.20-.20,architecture)}
  mesh(new T.BoxGeometry(2.6,.35,2.8),0x62695f,0,.18,0,architecture);
  for(let i=0;i<8;i++){const rock=mesh(new T.DodecahedronGeometry(.30+i%3*.14,0),0x777668,Math.sin(i*2.1)*1.55,.28,Math.cos(i*2.1)*1.45,architecture);rock.rotation.y=i*.8}
 }else{
  const water=mesh(new T.CylinderGeometry(1.25,1.25,.07,32),0x426d79,0,.07,0,architecture);water.material.roughness=.2;
  for(let i=0;i<16;i++){const a=i*Math.PI/8;mesh(new T.DodecahedronGeometry(.29,0),0x818b7a,Math.cos(a)*1.35,.19,Math.sin(a)*1.35,architecture)}
  for(const x of [-1,1])mesh(new T.ConeGeometry(.19,.75,5),0x46755f,x,.39,-.9,architecture);
 }
 art.bake(architecture);
 const beacon=mesh(new T.OctahedronGeometry(.24),0xe5b871,0,q.id==='old_shrine'?3.35:2.4,0,g);beacon.material.emissive.setHex(0x9d682b);beacon.material.emissiveIntensity=1;
 g.position.set(q.x,0,q.z);scene.add(g);return [q,g,beacon];
});
const objects=new Map(),foes=new Map();let fx=[],worldEpoch=0;
function disposeGroup(g){scene.remove(g);g.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material){for(const m of Array.isArray(o.material)?o.material:[o.material])m.dispose();}});}
let impactUntil=-1;
function resetWorld(){impactUntil=-1;for(const id of ['mira-free-result','mira-reflection-result','relationship-result','mira-memory-source'])el(id).textContent='';npcDialogue.reset();worldEpoch++;for(const a of [...objects.values(),...foes.values()]){disposeGroup(a.g??a);}for(const a of fx)disposeGroup(a.line);fx=[];objects.clear();foes.clear();for(const t of s.trees){const g=new T.Group();art.shadow(g,t.kind==='wood'?1.5:.8);if(t.kind==='wood'){const scale=.85+(t.id%7)*.09;mesh(new T.CylinderGeometry(.14,.28,2.4,7),0x59432c,0,1.2*scale,0,g);for(let i=0;i<4;i++){const c=mesh(new T.ConeGeometry((1.44-i*.31)*scale,1.65*scale,9),[0x2b4934,0x3b5c3d,0x4d6946,0x647c50][i],0,(1.55+i*.64)*scale,0,g);c.rotation.y=t.id*.61+i*.8;c.position.x=Math.sin(t.id*2.1+i)*.15*scale;c.position.z=Math.cos(t.id*1.7+i)*.13*scale;c.scale.set(1+(t.id%3)*.12,1,1-(t.id%4)*.055);}}else{const rock=mesh(new T.DodecahedronGeometry(.72,0),0x777d71,0,.38,0,g);rock.scale.set(1,.68,.9);mesh(new T.DodecahedronGeometry(.28,0),0x5c6854,.48,.14,.18,g);}art.bake(g);g.position.set(t.x,0,t.z);scene.add(g);objects.set(t.id,g);}npc.g.position.set(s.npc.x,0,s.npc.z);}
resetWorld();
// The marked target with the most time left controls the window indicator.
const frostButton=el('prime-ember');
function frostState(){
 let until=s.time,count=0;
 if(!s.ended && s.player.hp>0 && s.player.style==='magic'){
  for(const enemy of s.enemies){
   if(enemy.hp>0 && enemy.frostUntil>s.time){
    count++;until=Math.max(until,enemy.frostUntil);
   }
  }
 }
 return {count,seconds:Math.min(4,until-s.time)};
}
function refreshFrost(){
 const {count,seconds}=frostState(),ready=el('element').value==='ember';
 frostButton.hidden=!count;frostButton.disabled=!count||ready;
 if(frostButton.dataset.count!==String(count)||frostButton.dataset.ready!==String(ready)){
  frostButton.dataset.count=String(count);frostButton.dataset.ready=String(ready);
  el('frost-hint').textContent=count+' marked · '+(ready?'Hit with Ember':'Switch to Ember');
 }
 el('frost-time').value=seconds;
}
frostButton.onclick=()=>{
 if(!frostState().count||el('element').value==='ember')return;
 el('element').value='ember';syncCombat();refreshFrost();
};
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
function effect(mesh,t){scene.add(mesh);fx.push({line:mesh,t});if(fx.length>48)disposeGroup(fx.shift().line)}
let audio=null,sound=false,tones=0;
el('sound').onclick=async()=>{if(sound){sound=false;el('sound').setAttribute('aria-pressed','false');el('sound').textContent='Sound off';return}try{audio??=new AudioContext();await audio.resume();sound=audio.state==='running';el('sound').setAttribute('aria-pressed',String(sound));el('sound').textContent=sound?'Sound on':'Sound unavailable'}catch{el('sound').textContent='Sound unavailable'}};
function impactSound(hit){if(!sound||!audio||audio.state!=='running'||document.hidden)return;try{const o=audio.createOscillator(),g=audio.createGain(),t=audio.currentTime;const combo=hit.hits.some(x=>x.combo);o.type=hit.style==='melee'?'triangle':'sine';o.frequency.setValueAtTime(combo?560:hit.critical?390:hit.style==='melee'?170:260,t);o.frequency.exponentialRampToValueAtTime(combo?220:75,t+.12);g.gain.setValueAtTime(.0001,t);g.gain.exponentialRampToValueAtTime(.045,t+.012);g.gain.exponentialRampToValueAtTime(.0001,t+.14);o.connect(g).connect(audio.destination);o.start(t);o.stop(t+.15);o.onended=()=>{o.disconnect();g.disconnect()};el('sound').dataset.tones=String(++tones)}catch{}}
function impact(){const hit=combatReport(s);if(!hit)return;swing=.22;impactUntil=s.time+.85;impactSound(hit);const banner=el('impact-banner');const damage=hit.hits.reduce((n,h)=>n+h.damage,0);banner.textContent=(hit.hits.some(x=>x.combo)?'THERMAL SHATTER · ':hit.critical?'CRITICAL · ':'')+damage+' damage';banner.dataset.element=hit.element;banner.dataset.combo=String(hit.hits.some(x=>x.combo));banner.dataset.damage=String(damage);const color=hit.hits.some(x=>x.combo)?0xff9944:hit.critical?0xffdf76:hit.element==='frost'?0x91e4ff:hit.element==='ember'?0xf18c46:{melee:0xffcf70,range:0x9effad,magic:0xb288ff}[hit.style];
 if(hit.area){const g=new T.Mesh(new T.RingGeometry(hit.radius-.12,hit.radius,48,1,hit.aim&&hit.style==='melee'?Math.atan2(-hit.aim.z,hit.aim.x)-Math.PI/3:0,hit.aim&&hit.style==='melee'?2*Math.PI/3:Math.PI*2),new T.MeshBasicMaterial({color,side:T.DoubleSide,transparent:true,opacity:.8}));g.rotation.x=-Math.PI/2;g.position.set(hit.x,.09,hit.z);effect(g,.32)}
 for(const target of hit.hits){const pts=[new T.Vector3(s.player.x,.9,s.player.z),new T.Vector3(target.x,1,target.z)];if(!reduceMotion){for(let i=0;i<6;i++){const a=i*Math.PI/3;pts.push(new T.Vector3(target.x,1,target.z),new T.Vector3(target.x+Math.cos(a)*.6,1.5,target.z+Math.sin(a)*.6))}}const g=new T.BufferGeometry().setFromPoints(pts);effect(new T.LineSegments(g,new T.LineBasicMaterial({color,transparent:true,opacity:.95})),hit.critical?.28:.18)}
 el('combat-feedback').textContent=(hit.chain?'CHAIN · ':'')+(hit.hits.some(x=>x.combo)?'THERMAL SHATTER · ':'')+(hit.critical?'CRITICAL · ':'')+(hit.area?'Surge':'Strike')+' · '+hit.hits.length+' target(s) · '+hit.hits.reduce((n,h)=>n+h.damage,0)+' damage';el('combat-feedback').dataset.strikes=String(Number(el('combat-feedback').dataset.strikes||0)+1);el('combat-feedback').dataset.hits=String(hit.hits.length);el('combat-feedback').dataset.element=hit.element;el('combat-feedback').dataset.combo=String(hit.hits.filter(x=>x.combo).length);
}
function strike(area=false){const before=s.player.cool,accepted=requestAttack(s,area===true);view.dataset.lastAttackRequest=JSON.stringify({accepted,cool:before,dodge:s.player.dodge,hp:s.player.hp,mana:s.player.mana,ended:s.ended,time:s.time,area});if(accepted)impact();view.dataset.attackCooldown=String(s.player.cool);view.dataset.attackReady=String(!s.ended&&s.player.cool===0&&s.player.dodge===0)}
function syncCombat(){const dirs={north:[0,-1],east:[1,0],south:[0,1],west:[-1,0]},a=dirs[el('aim').value];setAim(s,...(a??[null,null]));setElement(s,el('element').value)}
el('aim').onchange=syncCombat;el('element').onchange=syncCombat;
function refresh(){dungeonView();updateLandmarkGuide();const options=talentOptions(s);for(const btn of document.querySelectorAll('[data-talent]')){const q=options[Number(btn.dataset.talent)];btn.textContent=q?(q.name+(q.owned?' · learned':Number(btn.dataset.talent)>0?' · 10 gold, Lv 2':'')):'Choose a class';btn.disabled=!q?.available;}const expedition=expeditionStatus(s);el('expedition-journal').textContent=expeditionJournal(s);el('expedition-hint').textContent=explorationHint(s,LANDMARKS);const trail=trailStatus(s,LANDMARKS);el('trail-status').textContent=trail.text;el('trail-finish').disabled=!trail.ready||dist(s.player,s.npc)>=3;const fs=frontierStatus(s,LANDMARKS);el('frontier-status').textContent=fs.text;el('frontier-accept').disabled=!fs.available;el('frontier-claim').disabled=!fs.ready||fs.claimed||dist(s.player,s.npc)>=3;const follow=nextExpedition(s,LANDMARKS);el('expedition-next').textContent=follow?follow.title+' — '+follow.description:'';const epilogue=expeditionEpilogue(s);el('expedition-epilogue').textContent=epilogue?epilogue.title+' — '+epilogue.text:'';el('expedition-choice-status').textContent=expedition.text+(expedition.advice&&!expedition.claimed?' · '+expedition.advice:'');for(const btn of document.querySelectorAll('[data-expedition-choice]'))btn.disabled=Boolean(expedition.id);el('expedition-choice-claim').disabled=!expedition.ready||expedition.claimed||s.ended||Boolean(s.arena)||dist(s.player,s.npc)>=3;el('relationship-status').textContent='Mira: '+relationship(s).title+' · Trust '+relationship(s).trust;el('walk-mira').disabled=Boolean(s.arena||s.ended);el('mira-range').textContent=s.arena?'Return to the grove to meet Mira.':dist(s.player,s.npc)<3?'Mira is within speaking distance.':'Mira is '+dist(s.player,s.npc).toFixed(1)+' steps away.';el('campaign-status').textContent=campaignSummary(s).map(q=>q.title+': '+q.state).join(' | ');const p=s.player,qd=directorStatus(s);el('bounty-status').textContent=BOUNTIES.map(q=>q.name+': '+(s.bounties.includes(q.id)?'claimed':Math.min(q.target,bountyProgress(s,q.id))+'/'+q.target+' · '+q.reward+' gold')).join(' | ');for(const [q,g,beacon] of landmarkMeshes){g.visible=!s.crypt&&!s.arena;beacon.visible=!s.discoveries.includes(q.id);}el('explore-status').textContent=s.discoveries.length+' / '+LANDMARKS.length+' landmarks discovered';el('explore-journal').textContent=LANDMARKS.filter(q=>s.discoveries.includes(q.id)).map(q=>q.name).join(' · ')||'No discoveries yet';el('director-progress').textContent=qd?describe(qd)+' '+qd.progress+'/'+qd.target+' · Return to Mira to claim.':'Completed dynamic quests: '+s.director.completed.length;el('director-episodes').textContent=journal39.read().slice(-5).map(r=>r.outcome+': '+describe(r)).join(' | ')||'No recorded adventures.';el('director-memory').textContent='Learned quest outcomes: '+learner.summary().events.length;el('profession-status').textContent='Raw fish '+p.rawFish+' · Cooked fish '+p.cookedFish+' · Tonics '+p.tonics+' · Seeds '+p.seeds+' · Pond '+s.pond.stock+' · Garden '+(s.garden.readyAt===null?'empty':s.time>=s.garden.readyAt?'ready':'growing');el('weapon-status').textContent='Equipped: '+p.weapons[p.style];el('weapon-tier').textContent='Refinement: '+(p.refinements[p.weapons[p.style]]??0)+' / 3';el('class-ability').disabled=!p.classId||s.arena||s.ended||p.abilityCool>0;el('ability-status').textContent=p.summonTime>0?'Spectral skeleton active · '+Math.ceil(p.summonTime)+'s':p.abilityCool>0?'Ability cooldown '+Math.ceil(p.abilityCool)+'s':'Ability ready';el('class-status').textContent=p.classId?'Class: '+p.classId:'Class: Wanderer (choose a specialization)';el('class-select').disabled=Boolean(p.classId||s.arena||s.ended);el('class-choose').disabled=el('class-select').disabled;el('stats').textContent='HP '+Math.ceil(p.hp)+' / 100  •  Mana '+Math.floor(p.mana)+'  •  Stamina '+Math.floor(p.stamina)+'  •  Gold '+p.gold+'  •  Arrows '+p.arrows+'  •  Potions '+p.herbs;el('skills').textContent=Object.entries(p.xp).map(([k,x])=>k+' Lv '+level(x)+' ('+x+' XP)').join(' · ')+' | Wood '+p.wood+' Ore '+p.ore+' Gear +'+p.gear;el('exit-duel').disabled=!s.arena;el('status').textContent=s.arena?'Training arena · '+(s.ended?'Defeated':s.enemies.some(e=>e.hp>0)?'Rival active':'Rival defeated')+' · Return to grove when ready':s.ended?'Expedition ended':('Undead remaining: '+s.enemies.filter(e=>e.hp>0).length+' · Grove quest: '+s.npc.quest+' · Mira distance: '+dist(p,s.npc).toFixed(2));el('log').textContent=s.events.slice(-2).join(' | ');}
function select(style){cancelAttack(s);s.player.style=style;for(const b of document.querySelectorAll('[data-style]'))b.setAttribute('aria-pressed',String(b.dataset.style===style));}
for(const b of document.querySelectorAll('[data-style]'))b.onclick=()=>select(b.dataset.style);
el('bounty-claim').onclick=()=>{el('bounty-result').textContent=claimBounty(s,el('bounty-select').value)?'Bounty reward collected.':'Complete the bounty and return to Mira.';refresh();};el('explore').onclick=()=>{el('explore-result').textContent=explore(s)?'Landmark discovered; supplies collected.':'Approach an undiscovered landmark.';refresh();};for(const button of document.querySelectorAll('[data-trade]'))button.onclick=()=>{el('trade-result').textContent=trade(s,button.dataset.trade)?'Supplies purchased.':'Approach Mira with enough in-game gold.';refresh();};el('attack').onclick=()=>strike();el('surge').onclick=()=>strike(true);el('dodge').onclick=()=>tick(s,.05,{dodge:true,x:keys.has('left')?-1:keys.has('right')?1:0,z:keys.has('up')?-1:keys.has('down')?1:0});el('heal').onclick=()=>heal(s);el('interact').onclick=()=>interact(s);el('craft').onclick=()=>craft(s);el('wave').onclick=()=>nextWave(s);el('reset').onclick=()=>{learner.cancel();s=fresh();destination=null;keys.clear();syncCombat();select('melee');resetWorld();refresh();};
const km={w:'up',a:'left',s:'down',d:'right',ArrowUp:'up',ArrowLeft:'left',ArrowDown:'down',ArrowRight:'right'};
window.addEventListener('keydown',e=>{if(e.target.matches('input,textarea,select,[contenteditable]')||e.target.tagName==='BUTTON'&&e.key===' ')return;if(km[e.key]){keys.add(km[e.key]);destination=null;e.preventDefault();}if(e.key===' '){keys.add('attack');e.preventDefault();}if(e.key==='Shift')keys.add('dodge');if(e.key.toLowerCase()==='q'&&!e.repeat){strike(true);e.preventDefault();}if(e.key.toLowerCase()==='e'&&!e.repeat)interact(s);if(!e.repeat&&e.key.toLowerCase()==='h'){heal(s);e.preventDefault()}if(!e.repeat&&e.key.toLowerCase()==='f'){classAbility(s);e.preventDefault()}if(!e.repeat&&['1','2','3'].includes(e.key)){select(['melee','range','magic'][Number(e.key)-1]);e.preventDefault()}});
window.addEventListener('keyup',e=>{keys.delete(km[e.key]);if(e.key===' ')keys.delete('attack');if(e.key==='Shift')keys.delete('dodge');});window.addEventListener('blur',()=>{keys.clear();destination=null;cancelAttack(s);});
document.addEventListener('visibilitychange',()=>{keys.clear();destination=null;});
for(const b of document.querySelectorAll('[data-move]')){b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);keys.add(b.dataset.move);destination=null;};for(const event of ['pointerup','pointercancel','lostpointercapture'])b.addEventListener(event,()=>keys.delete(b.dataset.move));}
const botanicalGroup=new T.Group();scene.add(botanicalGroup);
function renderGarden(){botanicalGroup.clear();const mode=el('garden-pattern').value;const pts=grovePattern(55,mode);for(const p of pts){const flower=new T.Mesh(new T.SphereGeometry(.09,6,4),new T.MeshStandardMaterial({color:[0xe4c864,0xc486d6,0xf2ece1][p.color]}));flower.position.set(p.x,.12,p.z);botanicalGroup.add(flower)}el('garden-result').textContent=(mode==='golden'?'Golden-angle':'Radial')+' garden: '+pts.length+' decorative blooms.';el('garden-result').dataset.points=String(pts.length);}
el('garden-pattern').onchange=()=>{botanicalGroup.traverse(o=>{o.geometry?.dispose();o.material?.dispose()});renderGarden()};renderGarden();
const ray=new T.Raycaster();renderer.domElement.addEventListener('pointerdown',e=>{const rect=renderer.domElement.getBoundingClientRect();ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,1-(e.clientY-rect.top)/rect.height*2),camera);const a=ray.intersectObject(ground);if(a.length)destination=a[0].point;});
new ResizeObserver(()=>{if(view.clientWidth&&view.clientHeight){renderer.setSize(view.clientWidth,view.clientHeight);camera.aspect=view.clientWidth/view.clientHeight;camera.updateProjectionMatrix();}}).observe(view);
let policy=null,busy=false,policyTime=0,policyCount=0;
const actions=['approach','strike','withdraw','guard'];
(async()=>{try{ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./vendor/ort/',location.href).href;policy=await ort.InferenceSession.create('./rival.onnx',{executionProviders:['wasm']});el('duel').disabled=false;el('boss').disabled=false;el('neural').textContent='Local neural rival ready.';}catch{el('neural').textContent='Neural model unavailable; scripted gameplay remains available.';}})();
el('exit-duel').onclick=()=>{if(leaveDuel(s)){keys.clear();destination=null;syncCombat();select(s.player.style);resetWorld();refresh();el('neural').textContent='Local neural rival ready.';}};
el('duel').onclick=()=>{if(policy&&startDuel(s)){impactUntil=-1;npcDialogue.reset();worldEpoch++;policyCount=0;el('neural').textContent='Neural rival active.';}};
el('crypt').onclick=()=>{if(policy&&startCrypt(s)){impactUntil=-1;syncCombat();keys.clear();destination=null;npcDialogue.reset();worldEpoch++;policyCount=0;el('combat-feedback').textContent='Hollow Crypt trial started';el('crypt-status').textContent='Hollow Crypt · '+s.enemies.filter(e=>e.hp>0).length+' enemies remain';refresh();}};
el('boss').onclick=()=>{if(policy&&startBoss(s)){impactUntil=-1;syncCombat();keys.clear();destination=null;npcDialogue.reset();worldEpoch++;policyCount=0;el('combat-feedback').textContent='Thorn Warden trial started';el('neural').textContent='Thorn Warden active.';}};
async function rivalThink(){if(!policy||busy||s.ended)return;const current=s,epoch=worldEpoch,e=s.enemies.find(e=>e.kind==='rival'&&e.hp>0);if(!e)return;const p=s.player;busy=true;
 try{const obs=[Math.min(1,dist(e,p)/6),e.hp/e.max,p.hp/100,['melee','range','magic'].indexOf(p.style)/2,Number(e.cool>0),Number(p.dodge>0)];const out=await policy.run({observation:new ort.Tensor('float32',Float32Array.from(obs),[1,6])});const values=Array.from(out.logits.data);if(current!==s||epoch!==worldEpoch||!s.enemies.includes(e)||e.hp<=0||values.length!==4||!values.every(Number.isFinite))return;const act=adaptRival(s,e,values);e.neural=act;policyCount++;el('neural').textContent='Neural decision '+policyCount+': '+act+(e.boss?' · Thorn Warden reading '+e.adaptation:'');}
 catch{e.neural=null;el('neural').textContent='Neural inference unavailable; scripted fallback.';}finally{busy=false;}}
let npcModel=null,npcBusy=false;
(async()=>{try{ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./vendor/ort/',location.href).href;npcModel=await openNpc(ort);el('npc-ask').disabled=false;el('npc-answer').textContent='Mira is ready to talk.';}catch{el('npc-answer').textContent='Genesis NPC model unavailable.';}})();
el('npc-ask').onclick=async()=>{if(!npcModel||npcBusy||s.arena||s.ended||dist(s.player,s.npc)>3){el('npc-answer').textContent='Approach Mira first.';return;}const current=s,epoch=worldEpoch,state=s.npc.quest,kills=s.player.kills,q=el('npc-question').value;npcBusy=true;el('npc-ask').disabled=true;try{const out=await npcDialogue.ask(ort,npcModel,{name:'mira',state,kills},q,epoch);if(current!==s||epoch!==worldEpoch||s.arena||s.ended||dist(s.player,s.npc)>3||state!==s.npc.quest||kills!==s.player.kills){el('npc-answer').textContent='The situation changed. Ask again.';return;}el('npc-answer').textContent=out?'Mira: '+out:'Mira cannot answer that yet.';}catch{el('npc-answer').textContent='Mira cannot answer that yet.';}finally{npcBusy=false;el('npc-ask').disabled=false;}};
const gamepad=controller();window.addEventListener('gamepaddisconnected',()=>gamepad.reset());let last=performance.now(),hud=0;
function frame(now){botanicalGroup.visible=!s.crypt&&!s.arena;if(document.hidden){gamepad.reset();cancelAttack(s);last=now;requestAnimationFrame(frame);return;}const dt=Math.min(.05,Math.max(.001,(now-last)/1000));last=now;let x=Number(keys.has('right'))-Number(keys.has('left')),z=Number(keys.has('down'))-Number(keys.has('up'));const pad=gamepad.read(navigator.getGamepads?.(),document.hasFocus()&&!document.activeElement?.matches('input,textarea,select,[contenteditable]'));if(pad.x||pad.z){x=pad.x;z=pad.z;destination=null;}if(pad.interact)interact(s);if(pad.heal)heal(s);if(pad.style){const styles=['melee','range','magic'];select(styles[(styles.indexOf(s.player.style)+pad.style+3)%3]);}if(destination&&!x&&!z){const dx=destination.x-s.player.x,dz=destination.z-s.player.z,d=Math.hypot(dx,dz);if(d<.3)destination=null;else{x=dx/d;z=dz/d;}}
 if(keys.has('attack')||pad.attack)strike();tick(s,dt,{x,z,dodge:keys.has('dodge')||pad.dodge});if(flushAttack(s))impact();policyTime+=dt;if(policyTime>.2){policyTime=0;void rivalThink();}
 const p=s.player;const walking=animateActor(player,p.x,p.z,dt);view.dataset.walking=String(walking);player.g.position.set(p.x,0,p.z);const aim=aimState(s).aim;if(aim)player.g.rotation.y=Math.atan2(aim.x,aim.z);else if(x||z)player.g.rotation.y=Math.atan2(x,z);swing=Math.max(0,swing-dt);weaponPivot.rotation.z=swing&&!reduceMotion?-Math.sin(Math.PI*swing/.22)*1.9:0;weaponPivot.rotation.x=swing&&!reduceMotion?-.6:0;blade.material.color.setHex([0xc6c9bc,0x88be9b,0x91a7ef,0xeac66e][equipmentRarity(s)]);el('combat-feedback').dataset.swing=String(swing>0);el('impact-banner').dataset.active=String(s.time<impactUntil);el('rarity').textContent=RARITY[equipmentRarity(s)]+' '+p.weapons[p.style]+' · +'+(2*equipmentRarity(s))+' base damage';ring.position.set(p.x,.06,p.z);ring.scale.setScalar((WEAPONS[p.weapons[p.style]]?.reach??STYLES[p.style].reach)/2);
 for(const t of s.trees)objects.get(t.id).visible=!s.crypt&&t.stock>0;
 for(const [id,a] of foes){if(!s.enemies.some(e=>e.id===id)){disposeGroup(a.g);foes.delete(id);}}
 for(const e of s.enemies){let a=foes.get(e.id);if(!a){a=e.boss?wardenActor():actor(e.kind==='wraith'?0x819bb4:e.kind==='brute'?0x6f536f:e.kind==='spitter'?0x99a04f:0x6e9465,e.kind);const scale=e.boss?1.55:e.kind==='brute'?1.3:e.kind==='wraith'?.8:1;a.g.scale.setScalar(scale);a.scale=scale;const warning=new T.Mesh(new T.RingGeometry(.94,1,48),new T.MeshBasicMaterial({color:0xe87037,side:T.DoubleSide,transparent:true,opacity:.8}));warning.rotation.x=-Math.PI/2;warning.position.y=.065;warning.visible=false;a.g.add(warning);a.warning=warning;
 // Static ice halo, distinct from the larger windup radius.
 const ice=new T.Mesh(new T.RingGeometry(.57,.66,6),new T.MeshBasicMaterial({
  side:T.DoubleSide,color:0x88e6ff,transparent:true,opacity:.88,depthWrite:false
 }));
 ice.rotation.x=-Math.PI/2;ice.position.y=.105;ice.visible=false;
 a.g.add(ice);a.ice=ice;foes.set(e.id,a);}a.g.visible=e.hp>0;a.ice.visible=e.hp>0&&e.frostUntil>s.time;animateActor(a,e.x,e.z,dt);a.g.position.set(e.x,0,e.z);a.g.rotation.y=Math.atan2(p.x-e.x,p.z-e.z);a.body.material.emissive.setHex(e.wind>0?0xaa2510:e.flash>0?0xbb9922:0);const threat=enemyTelegraph(e);a.warning.visible=!!threat&&e.hp>0;if(threat){a.warning.scale.setScalar(threat.radius/a.scale);a.warning.material.opacity=.55+.3*(1-Math.min(1,threat.remaining));}}
 refreshFrost();
 const threats=s.enemies.filter(e=>e.hp>0&&enemyTelegraph(e)).map(e=>({e,t:enemyTelegraph(e)}));const inReach=threats.filter(({e,t})=>dist(e,p)<=t.radius).sort((a,b)=>a.t.remaining-b.t.remaining);const warning=el('threat-hud');const level=inReach.length?'danger':threats.length?'near':'clear';const message=inReach.length?'Attack windup nearby — dodge or move away':threats.length?'Enemy preparing an attack':'No active attack windup';if(warning.textContent!==message)warning.textContent=message;warning.dataset.level=level;view.dataset.threat=level;warning.dataset.count=String(inReach.length);const meter=el('threat-meter');meter.hidden=!inReach.length;meter.value=inReach.length?Math.min(1.1,inReach[0].t.remaining):0;view.dataset.threatCount=String(inReach.length);view.dataset.threatRemaining=String(inReach.length?inReach[0].t.remaining:0);const vitality=el('world-vitality');vitality.value=Math.max(0,Math.min(100,p.hp));el('world-vitality-label').textContent='Health '+Math.ceil(p.hp)+'/100';vitality.dataset.low=String(p.hp<=25);const mana=el('world-mana');mana.value=Math.max(0,Math.min(50,p.mana));const label='Mana '+Math.ceil(p.mana)+'/50';if(el('world-mana-label').textContent!==label)el('world-mana-label').textContent=label;mana.dataset.low=String(p.mana<8);const ready=!s.ended&&p.cool===0&&p.dodge===0;const attackStatus=el('attack-status');const attackText=s.ended?'Expedition ended':p.dodge>0?'Recovering from dodge':p.cool>0?'Attack recovering':'Attack ready';if(attackStatus.textContent!==attackText)attackStatus.textContent=attackText;attackStatus.dataset.ready=String(ready);
 const boss=s.enemies.find(e=>e.boss);const bossHud=el('warden-hud'),bossBar=el('warden-health');bossHud.hidden=!boss||boss.hp<=0;if(boss&&boss.max>0){bossBar.max=boss.max;bossBar.value=Math.max(0,Math.min(boss.max,boss.hp));bossHud.dataset.phase=String(boss.hp<=boss.max/2?2:1);const text='Thorn Warden · '+Math.ceil(boss.hp)+' / '+boss.max+' HP';if(el('warden-health-label').textContent!==text)el('warden-health-label').textContent=text;view.dataset.bossHp=String(boss.hp)}else{delete view.dataset.bossHp;}el('boss').disabled=!policy||!!s.arena||s.ended;el('crypt').disabled=el('boss').disabled;el('crypt-status').textContent=s.crypt?'Hollow Crypt · '+s.enemies.filter(e=>e.hp>0).length+' enemies remain':'Hollow Crypt trial available';el('boss-status').textContent=boss?'Thorn Warden · '+Math.ceil(boss.hp)+' / '+boss.max+' HP · Phase '+(boss.hp<=boss.max/2?2:1)+(boss.wind>0?' · SLAM incoming':''):'No boss trial active';el('boss-status').dataset.telegraphs=String(s.enemies.filter(e=>e.hp>0&&enemyTelegraph(e)).length);
 for(const a of fx){a.t-=dt;a.line.material.opacity=Math.min(.95,Math.max(0,a.t*5));}for(const a of fx.filter(a=>a.t<=0)){scene.remove(a.line);a.line.geometry.dispose();a.line.material.dispose();}fx=fx.filter(a=>a.t>0);
 if(!reduceMotion){fire.scale.set(1,1+Math.sin(now*.009)*.12,1);fire.rotation.y=now*.0007;}fill119.position.set(p.x+.6,2.7,p.z+1);if(!reduceMotion){motes.position.y=Math.sin(now*.0008)*.38;mist.position.y=Math.sin(now*.00035)*.12;}camera.position.set(p.x+7,9.2,p.z+11);camera.lookAt(p.x,0,p.z);renderer.render(scene,camera);view.dataset.simTime=String(s.time);view.dataset.attackCooldown=String(p.cool);view.dataset.attackReady=String(!s.ended&&p.cool===0&&p.dodge===0);view.dataset.playerHp=String(p.hp);view.dataset.playerMana=String(p.mana);view.dataset.drawCalls=String(renderer.info.render.calls);view.dataset.triangles=String(renderer.info.render.triangles);view.dataset.landmarkArchitecture=String(landmarkMeshes.filter(([,g])=>g.visible).length);view.dataset.outdoorVisible=String([...objects.values()].some(o=>o.visible)||groveProps.visible||hut.visible||path.visible||landmarkMeshes.some(([,g])=>g.visible));hud+=dt;if(hud>.1){refresh();hud=0;}requestAnimationFrame(frame);}
el('class-choose').onclick=()=>{chooseClass(s,el('class-select').value);refresh();};for(const btn of document.querySelectorAll('[data-talent]'))btn.onclick=()=>{learnTalent(s,Number(btn.dataset.talent));refresh()};
el('weapon-equip').onclick=()=>{const ok=equipWeapon(s,el('weapon-select').value);if(ok)select(s.player.style);el('weapon-result').textContent=ok?'Weapon equipped.':'Weapon unavailable: train its combat skill first.';refresh();};el('weapon-refine').onclick=()=>{const id=s.player.weapons[s.player.style];el('weapon-result').textContent=refineWeapon(s,id)?'Weapon refined.':'Refinement requires the campfire, weapon mastery, smithing level and materials.';refresh();};el('class-ability').onclick=()=>{classAbility(s);refresh();};let proposed=null,proposalWorld=null;el('director-ask').onclick=()=>{const choices=learner.rank(s);proposed=choices[0]??null;proposalWorld=s;el('director-alternatives').replaceChildren();for(const q of choices){const o=document.createElement('option');o.value=q.kind;o.textContent=describe(q);el('director-alternatives').append(o);}el('director-result').textContent=proposed&&validate(s,proposed)?describe(proposed):'No new objective available.';};el('director-alternatives').onchange=()=>{proposed=learner.rank(s).find(q=>q.kind===el('director-alternatives').value)??null;proposalWorld=s;el('director-result').textContent=proposed?describe(proposed):'No new objective available.';};el('director-accept').onclick=()=>{const ok=proposalWorld===s&&proposed&&learner.start(s,proposed)&&accept(s,proposed);el('director-result').textContent=ok?'Objective accepted.':'Objective unavailable or stale.';proposed=null;refresh();};el('director-claim').onclick=()=>{const q=directorStatus(s),ok=claim(s);if(ok){learner.feedback(q.kind,1);journal39.record(q,'completed');}el('director-result').textContent=ok?'Objective completed; 5 gold earned.':'Complete the objective and return to Mira.';refresh();};el('director-decline').onclick=()=>{if(proposed&&proposalWorld===s&&learner.start(s,proposed)){learner.feedback(proposed.kind,0);journal39.record(proposed,'declined');}proposed=null;refresh();el('director-result').textContent='Preference recorded; request another objective.';};el('director-clear-memory').onclick=()=>{learner.clear();journal39.clear();refresh();};for(const button of document.querySelectorAll('[data-profession]'))button.onclick=()=>{el('profession-result').textContent=profession(s,button.dataset.profession)?'Action completed.':'Move to the correct station or check supplies and cooldown.';refresh();};
refresh();requestAnimationFrame(frame);

const localJournal=journalV20(localStorage);function showJournal(){const rows=localJournal.read();el('journal').textContent=rows.length?rows.map(r=>r.question+' — '+r.answer).join('\\n'):'No saved notes.';}el('journal-save').onclick=()=>{localJournal.save(npcDialogue.history());showJournal();};el('journal-clear').onclick=()=>{localJournal.clear();showJournal();};showJournal();

el('quest-objective').onclick=()=>{el('quest-objective-result').textContent=questObjectiveV21(s.npc.quest,s.player.kills);};

el('supply-quest').onclick=()=>{el('supply-result').textContent=supplyQuest(s,'interact');};el('supply-status').onclick=()=>{el('supply-result').textContent=supplyQuest(s,'status');};

const ach=achievementStore(localStorage);function showAchievements(){el('achievement-result').textContent=ach.read().join(' · ')||'No saved achievements.';}el('achievement-save').onclick=()=>{ach.save(s);showAchievements();};el('achievement-clear').onclick=()=>{ach.clear();showAchievements();};showAchievements();

el('ward-quest').onclick=()=>{el('ward-result').textContent=wardQuest(s,'interact');};el('ward-status').onclick=()=>{el('ward-result').textContent=wardQuest(s,'status');};

el('restoration-quest').onclick=()=>{el('restoration-result').textContent=restorationQuest(s,'interact');};el('restoration-status').onclick=()=>{el('restoration-result').textContent=restorationQuest(s,'status');};

el('progression-status').onclick=()=>{const p=progressionV26(s);el('progression-result').textContent=p?p.completed+'/3 quests completed · '+p.next:'Progression unavailable.';};el('progression-save').onclick=()=>{const ok=saveJournalV26(s,localStorage),p=ok?readJournalV26(localStorage):null;el('progression-result').textContent=p?'Saved journal: '+p.completed+'/3 completed. Journal does not restore quest rewards.':'Could not save journal.';};

el('quest-help').onclick=()=>{const q=el('quest-help-question').value;el('quest-help-result').textContent=questDialogue34(s,q)??'Ask about supplies, remaining quests, the next restoration quest, material readiness, current materials, quest progress or total quest cost.';};

function checkpointStatus(){const available=Boolean(resumeCheckpoint(localStorage));el('checkpoint-status').textContent=available?'Saved character available on this device.':'No saved character on this device.';el('checkpoint-status').dataset.available=String(available);el('profile-resume').disabled=!available;}
checkpointStatus();
el('profile-save').onclick=()=>{el('profile-result').textContent=saveCheckpoint(s,localStorage)?'Character and Mira memories saved on this device.':'Save unavailable during training or storage error.';checkpointStatus();};
el('profile-resume').onclick=()=>{const restored=resumeCheckpoint(localStorage);if(!restored){el('profile-result').textContent='No valid saved character.';return;}learner.cancel();s=restored.state;syncCombat();destination=null;keys.clear();select(s.player.style);resetWorld();refresh();el('profile-result').textContent=restored.memory?'Character and Mira memories resumed in a new expedition.':'Legacy character resumed; no valid saved Mira memories.';};

el('campaign-claim').onclick=()=>{const q=campaign(s),next=q.status().find(x=>!x.claimed);el('campaign-result').textContent=next&&q.claim(next.id)?'Chapter completed; reward collected.':'Finish the current chapter and return to Mira.';refresh();};
el('camp-rest').onclick=()=>{el('camp-result').textContent=campRest(s)?'Rested at camp; meal consumed.':'Bring cooked fish to camp, away from enemies, when recovery is needed.';refresh();};

for(const btn of document.querySelectorAll('[data-conversation]'))btn.onclick=()=>{el('relationship-result').textContent=chooseConversation(s,btn.dataset.conversation)??'Approach Mira, check the requirement, or choose a new conversation.';refresh();};

el('mira-advice').onclick=()=>{el('mira-advice-result').textContent=miraAdvice(s)?.text??'Approach Mira outside the arena.';};

for(const btn of document.querySelectorAll('[data-expedition-choice]'))btn.onclick=()=>{el('expedition-choice-result').textContent=chooseExpedition(s,btn.dataset.expeditionChoice)?'Expedition accepted.':'Choice unavailable; approach Mira and earn her trust.';refresh();};el('expedition-choice-claim').onclick=()=>{el('expedition-choice-result').textContent=claimExpedition(s)?'Expedition complete; '+expeditionStatus(s).reward+' gold earned.':'Complete your objective and return to Mira.';refresh();};

el('frontier-accept').onclick=()=>{acceptFrontier(s,LANDMARKS);refresh()};el('frontier-claim').onclick=()=>{claimFrontier(s,LANDMARKS);refresh()};

el('trail-finish').onclick=()=>{finishTrail(s,LANDMARKS);refresh()};

el('route-hint').onclick=()=>{const r=s.crypt?routeHint(s.player,el('guide-destination').value):null;el('route-hint-result').textContent=r?.status==='available'?r.text:'Route unavailable.';el('route-hint-result').dataset.direction=r?.direction??'none';};

el('mira-reflect').onclick=()=>{el('mira-reflection-result').textContent=reflectMira(s,el('mira-topic').value)?.text??'Approach Mira outside the arena.';};

function updateLandmarkGuide(){
 const target=LANDMARKS.find(q=>q.id===el('landmark-target').value),out=el('landmark-bearing'),button=el('walk-landmark');
 const disabled=!target||s.arena||s.ended;
 el('landmark-target').disabled=Boolean(s.arena||s.ended);button.disabled=Boolean(disabled);
 if(disabled){out.textContent='Landmark guide available in the grove.';return;}
 const dx=target.x-s.player.x,dz=target.z-s.player.z,d=Math.hypot(dx,dz);
 const direction=[Math.abs(dz)>.5?(dz<0?'north':'south'):'',Math.abs(dx)>.5?(dx<0?'west':'east'):''].filter(Boolean).join('-')||'here';
 out.textContent=target.name+' · '+(d<=2.5?'within inspection range':direction+' · '+d.toFixed(1)+' steps')+(s.discoveries.includes(target.id)?' · discovered':'');
}
el('landmark-target').onchange=()=>{destination=null;updateLandmarkGuide()};
el('walk-landmark').onclick=()=>{const q=LANDMARKS.find(x=>x.id===el('landmark-target').value);if(q&&!s.arena&&!s.ended){keys.clear();destination={x:q.x,z:q.z};el('walk-landmark').blur()}};
el('walk-mira').onclick=()=>{if(!s.arena&&!s.ended){keys.clear();destination={x:s.npc.x,z:s.npc.z};el('walk-mira').blur()}};
el('mira-free-ask').onclick=()=>{const result=askMira(s,el('mira-free-question').value);el('mira-free-result').textContent=result?.text??'Mira cannot answer that here. Approach her or choose a topic.';const event=result?.episode;const index=relationship(s).choices.indexOf(event);el('mira-memory-source').textContent=event&&index>=0?'Grounded in your recorded conversation #'+(index+1)+' ('+event+').':'';};