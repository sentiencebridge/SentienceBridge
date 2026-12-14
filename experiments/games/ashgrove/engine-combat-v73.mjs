import {walkable,lineOfSight,moveCrypt,pursueCrypt} from './crypt-v73.mjs';
// Ashgrove working title: original single-player fantasy survival RPG, deterministic simulation.
export const STYLES={melee:{reach:2.2,damage:18,cool:0.55,cost:0},range:{reach:9,damage:12,cool:0.8,cost:0},magic:{reach:7,damage:24,cool:1.0,cost:8}};
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
export const dist=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z);
export function level(x){return Math.min(99,1+Math.floor(Math.sqrt(Math.max(0,x)/35)));}
export const CLASSES=Object.freeze({guardian:Object.freeze(['melee','defense','smithing']),ranger:Object.freeze(['range','woodcutting','fishing']),arcanist:Object.freeze(['magic','smithing']),druid:Object.freeze(['healing','woodcutting','farming']),necromancer:Object.freeze(['magic','healing','summoning'])});
export const TALENTS=Object.freeze(Object.fromEntries(Object.entries({guardian:['Vanguard','Shieldbreaker','Ironheart'],ranger:['Pathfinder','Volley Master','Fleetfoot'],arcanist:['Runespark','Shatterweaver','Spellkeeper'],druid:['Wildheart','Briarstrike','Springward'],necromancer:['Grave Pact','Soulcleaver','Nightward']}).map(([k,v])=>[k,Object.freeze(v)])));
const classStyle={guardian:'melee',ranger:'range',arcanist:'magic',druid:'melee',necromancer:'magic'};
export function talentOptions(s){const p=s.player,tree=TALENTS[p.classId]??[],owned=p.talents??[];return tree.map((name,i)=>({id:i,name,owned:owned.includes(i),available:!s.arena&&!s.ended&&!owned.includes(i)&&(i===0||owned.includes(0)&&!owned.some(x=>x>0)&&level(p.xp[classStyle[p.classId]])>=2&&p.gold>=10)}))}
export function learnTalent(s,id){const p=s.player,q=talentOptions(s).find(x=>x.id===id);if(!q?.available)return false;p.talents??=[];p.talents.push(id);if(id>0)p.gold-=10;return true}
export function validTalents(classId,values){return Array.isArray(values)&&values.length<=2&&new Set(values).size===values.length&&values.every(x=>Number.isInteger(x)&&x>=0&&x<=2)&&(!values.length||Object.hasOwn(TALENTS,classId)&&values.includes(0))}
const talent=(p,id)=>p.talents?.includes(id)&&Object.hasOwn(TALENTS,p.classId);
export const WEAPONS=Object.freeze(Object.fromEntries(Object.entries({
 sword:{style:'melee',reach:2.2,damage:18,cool:.55,cost:0,min:1},axe:{style:'melee',reach:2.3,damage:28,cool:1.05,cost:0,min:2},dagger:{style:'melee',reach:1.6,damage:10,cool:.3,cost:0,min:1},hammer:{style:'melee',reach:2.1,damage:34,cool:1.35,cost:0,min:3},spear:{style:'melee',reach:3.4,damage:16,cool:.75,cost:0,min:1},bow:{style:'range',reach:9,damage:12,cool:.8,cost:0,min:1},crossbow:{style:'range',reach:10,damage:21,cool:1.4,cost:0,min:2},staff:{style:'magic',reach:7,damage:24,cool:1,cost:8,min:1},wand:{style:'magic',reach:6,damage:13,cool:.55,cost:5,min:1},scythe:{style:'magic',reach:3.2,damage:27,cool:.9,cost:9,min:1}
}).map(([id,s])=>[id,Object.freeze(s)])));
export function equipWeapon(s,id){const p=s?.player,w=Object.hasOwn(WEAPONS,id)?WEAPONS[id]:null;if(!p||!w||s.ended||s.arena||level(p.xp[w.style])<w.min)return false;p.weapons[w.style]=id;p.style=w.style;return true;}
export function refineWeapon(s,id){const p=s?.player,w=Object.hasOwn(WEAPONS,id)?WEAPONS[id]:null;if(!p||!w||s.ended||s.arena||dist(p,s.camp)>2.5)return false;const tier=p.refinements[id]??0,next=tier+1;if(tier>=3||level(p.xp[id])<next+1||level(p.xp.smithing)<next||p.wood<next||p.ore<next)return false;p.wood-=next;p.ore-=next;p.refinements[id]=next;gain(p,'smithing',20*next);note(s,'Refined '+id+' to tier '+next);return true;}
// Fixed, discoverable exploration rewards. No paid loot or random purchases.
export const LANDMARKS=Object.freeze([{id:'old_shrine',name:'Old Shrine',x:11,z:-9,wood:0,ore:2,gold:10},{id:'fallen_watchtower',name:'Fallen Watchtower',x:-14,z:-13,wood:2,ore:1,gold:10},{id:'silver_spring',name:'Silver Spring',x:16,z:12,wood:1,ore:0,gold:10}].map(Object.freeze));
// One-time local expedition bounties. Rewards are earned, never purchased.
export const BOUNTIES=Object.freeze([{id:'pathfinder',name:'Pathfinder',target:2,reward:12},{id:'grove_guard',name:'Grove Guard',target:5,reward:15},{id:'artisan',name:'Artisan',target:2,reward:10}].map(Object.freeze));
export function bountyProgress(s,id){if(!s||!BOUNTIES.some(q=>q.id===id))return 0;return id==='pathfinder'?s.discoveries.length:id==='grove_guard'?s.player.kills:s.player.gear;}
export function claimBounty(s,id){const q=BOUNTIES.find(q=>q.id===id);if(!q||!s||s.ended||s.arena||dist(s.player,s.npc)>=3||s.bounties.includes(id)||bountyProgress(s,id)<q.target)return false;s.bounties.push(id);s.player.gold+=q.reward;note(s,'Bounty complete: '+q.name);return true;}
export function explore(s){if(!s||s.ended||s.arena)return null;const p=s.player,q=LANDMARKS.find(q=>dist(p,q)<=2.5&&!s.discoveries.includes(q.id));if(!q)return null;s.discoveries.push(q.id);p.wood+=q.wood;p.ore+=q.ore;p.gold+=q.gold;note(s,'Discovered '+q.name);return q.id;}
export const GOODS=Object.freeze({arrows:Object.freeze({price:5,amount:12}),herbs:Object.freeze({price:8,amount:1}),seeds:Object.freeze({price:4,amount:1})});
export function trade(s,id){const p=s?.player,g=Object.hasOwn(GOODS,id)?GOODS[id]:null;if(!p||!g||s.ended||s.arena||dist(p,s.npc)>3||p.gold<g.price)return false;p.gold-=g.price;p[id]+=g.amount;note(s,'Bought '+g.amount+' '+id+' from Mira');return true;}
export function classAbility(s){const p=s?.player;if(!p?.classId||s.ended||s.arena||p.abilityCool>0)return false;
 const target=s.enemies.filter(e=>e.hp>0&&dist(e,p)<=5).sort((a,b)=>dist(a,p)-dist(b,p)||a.id-b.id)[0];
 switch(p.classId){
 case 'guardian':if(p.stamina<20)return false;p.stamina-=20;p.guard=3;break;
 case 'ranger':if(!target||p.stamina<15)return false;p.stamina-=15;target.slow=4;break;
 case 'arcanist':if(!target||p.mana<12)return false;p.mana-=12;target.slow=3;target.flash=.4;break;
 case 'druid':if(p.hp>=100||p.mana<12)return false;p.mana-=12;p.hp=Math.min(100,p.hp+20);gain(p,'healing',12);break;
 case 'necromancer':if(p.mana<15||p.summonTime>0)return false;p.mana-=15;p.summonTime=12;p.summonCool=0;break;
 default:return false;
 }p.abilityCool=8;note(s,p.classId+' ability activated');return true;
}
export function profession(s,action){
 const p=s?.player;if(!p||s.ended||s.arena)return false;
 const {pond,camp,garden}=s;
 if(action==='fletch'){if(dist(p,camp)>2.5||p.wood<1)return false;p.wood--;p.arrows+=8;gain(p,'fletching',20);note(s,'Made eight arrows');return true;}
 if(action==='brew'){if(dist(p,camp)>2.5||p.herbs<2)return false;p.herbs-=2;p.tonics++;gain(p,'alchemy',30);note(s,'Brewed a mana tonic');return true;}
 if(action==='drink'){if(p.tonics<1||p.mana>=50)return false;p.tonics--;p.mana=Math.min(50,p.mana+25);note(s,'Restored mana');return true;}
 if(action==='fish'){if(dist(p,pond)>2.5||pond.stock<1||p.fishCool>0)return false;pond.stock--;p.rawFish++;p.fishCool=2;gain(p,'fishing',20);note(s,'Caught a fish');return true;}
 if(action==='cook'){if(dist(p,camp)>2.5||p.rawFish<1)return false;p.rawFish--;p.cookedFish++;gain(p,'cooking',25);note(s,'Cooked a fish');return true;}
 if(action==='eat'){if(p.cookedFish<1||p.hp>=100)return false;p.cookedFish--;p.hp=Math.min(100,p.hp+22);note(s,'Ate cooked fish');return true;}
 if(action==='plant'){if(dist(p,garden)>2.5||p.seeds<1||garden.readyAt!==null)return false;p.seeds--;garden.readyAt=s.time+20;note(s,'Herbs planted');return true;}
 if(action==='harvest'){if(dist(p,garden)>2.5||garden.readyAt===null||s.time<garden.readyAt)return false;garden.readyAt=null;p.herbs++;p.seeds++;gain(p,'farming',30);note(s,'Harvested medicinal herbs');return true;}
 return false;
}
const skillNames=['melee','range','magic','gather','craft','defense','woodcutting','mining','smithing','healing','summoning','fishing','cooking','farming','fletching','alchemy',...Object.keys(WEAPONS)];
export function chooseClass(s,id){if(!s?.player||s.arena||s.ended||s.player.classId||!Object.hasOwn(CLASSES,id))return false;s.player.classId=id;return true;}

const xp=()=>Object.fromEntries(skillNames.map(k=>[k,0]));
export function fresh(seed=17){
 if(!Number.isSafeInteger(seed)||seed<0||seed>4294967295)throw Error('seed');
 let n=seed>>>0;const rand=()=>{n=(Math.imul(n,1664525)+1013904223)>>>0;return n/4294967296;};
 const trees=Array.from({length:36},(_,i)=>({id:i,x:(rand()-.5)*48,z:(rand()-.5)*48,kind:i%3===0?'ore':'wood',stock:3})).filter(x=>Math.hypot(x.x,x.z)>5);
 return {seed,time:0,discoveries:[],bounties:[],pond:{x:5,z:4,stock:8,refillAt:20},camp:{x:-3,z:2},garden:{x:-5,z:3,readyAt:null},director:{active:null,completed:[]},player:{x:0,z:2,hp:100,mana:50,stamina:100,cool:0,dodge:0,style:'melee',classId:null,rawFish:0,cookedFish:0,seeds:2,tonics:0,refinements:{},rarity:{},talents:[],fishCool:0,gatheredWood:0,gatheredOre:0,weapons:{melee:'sword',range:'bow',magic:'staff'},abilityCool:0,guard:0,summonTime:0,summonCool:0,xp:xp(),wood:0,ore:0,herbs:2,arrows:25,gold:0,gear:0,kills:0},npc:{x:1,z:-2,met:false,quest:'unstarted',memory:[]},trees,enemies:Array.from({length:6},(_,i)=>spawn(i,8+i%3*3, i*2.399)),events:[],nextId:6,ended:false};
}
function spawn(id,r,a){return {id,x:Math.cos(a)*r,z:Math.sin(a)*r,hp:45+(id%3)*10,max:45+(id%3)*10,kind:id>=6&&id%6===3?'wraith':id%3===1?'spitter':id%3===2?'brute':'walker',wind:0,cool:0,flash:0};}
function note(s,t){s.events.push(t);if(s.events.length>8)s.events.shift();}
function gain(p,k,n){p.xp[k]+=Math.floor(n*(CLASSES[p.classId]?.includes(k)?1.2:1));}
// All announced threat circles match the actual resolution radius.
const bossPhase=e=>e.boss&&e.hp<=e.max/2?2:1;
const attackRadius=e=>e.boss?(bossPhase(e)===2?(e.crypt?4.6:4.2):3.2):e.kind==='spitter'?5.5:e.kind==='wraith'?1.8:2.1;
export function enemyTelegraph(e){return e.wind>0?{radius:e.windReach??attackRadius(e),remaining:e.wind,phase:bossPhase(e)}:null}
export function enemyIntent(e,p){
 const d=dist(e,p),reach=e.boss?attackRadius(e)-.25:e.kind==='spitter'?5:1.65;
 if(e.wind>0)return 'windup';
 if(e.boss&&e.cool<=0&&d<=reach&&e.neural!=='withdraw'&&e.neural!=='guard')return 'attack';
 if(e.kind==='rival'&&e.neural){if(e.neural==='withdraw')return 'withdraw';if(e.neural==='guard')return 'recover';if(e.neural==='strike'&&d<=reach&&e.cool<=0)return 'attack';return 'chase';}
 if(e.cool>0&&d<=reach)return 'recover';
 if(d<=reach)return 'attack';
 return 'chase';
}
export function tick(s,dt,input={}){
 if(!Number.isFinite(dt)||dt<=0||dt>0.1||s.ended)return;
 const p=s.player;s.time+=dt;p.fishCool=Math.max(0,p.fishCool-dt);if(s.time>=s.pond.refillAt){s.pond.stock=Math.min(8,s.pond.stock+1);s.pond.refillAt=s.time+20;}p.cool=Math.max(0,p.cool-dt);p.abilityCool=Math.max(0,p.abilityCool-dt);p.guard=Math.max(0,p.guard-dt);p.summonTime=Math.max(0,p.summonTime-dt);p.summonCool=Math.max(0,p.summonCool-dt);p.dodge=Math.max(0,p.dodge-dt);p.mana=clamp(p.mana+dt*(talent(p,2)&&classStyle[p.classId]==='magic'?3:2),0,50);p.stamina=clamp(p.stamina+dt*(talent(p,2)?19:15),0,100);
 const x=Number.isFinite(input.x)?clamp(input.x,-1,1):0,z=Number.isFinite(input.z)?clamp(input.z,-1,1):0,n=Math.max(1,Math.hypot(x,z));
 if(input.dodge&&p.stamina>=25&&p.dodge===0){p.stamina-=25;p.dodge=.36;cancelAttack(s);}
 const speed=p.dodge>0?9:4.8;
 if(s.crypt)moveCrypt(p,p.x+x/n*speed*dt,p.z+z/n*speed*dt);else{p.x=clamp(p.x+x/n*speed*dt,-28,28);p.z=clamp(p.z+z/n*speed*dt,-28,28);}
 if(input.attack)attack(s);
 if(!s.arena&&p.summonTime>0&&p.summonCool===0){const foe=s.enemies.filter(e=>e.hp>0&&dist(e,p)<=5).sort((a,b)=>dist(a,p)-dist(b,p)||a.id-b.id)[0];if(foe){p.summonCool=1.2;foe.hp=Math.max(0,foe.hp-8-Math.min(8,level(p.xp.summoning)-1));foe.flash=.18;gain(p,'summoning',8);if(!foe.hp){p.kills++;p.gold+=5;gain(p,'summoning',24);note(s,'Spectral skeleton defeated undead');}}}
 for(const e of s.enemies){
  if(e.hp<=0)continue;e.slow=Math.max(0,(e.slow??0)-dt);e.cool=Math.max(0,e.cool-dt);e.flash=Math.max(0,e.flash-dt);
  const d=dist(e,p);if(e.wind>0){e.wind-=dt;if(e.wind<=0){e.wind=0;e.cool=1.1;const reach=e.windReach??attackRadius(e);const raw=e.windDamage??(e.kind==='brute'?17:e.kind==='spitter'?9:11);if(d<=reach&&p.dodge<=0&&(!s.crypt||lineOfSight(e,p))){const damage=Math.ceil(raw*(p.guard>0?.5:1));p.hp=Math.max(0,p.hp-damage);gain(p,'defense',5);note(s,'Hit for '+damage);}}continue;}
  if(s.crypt&&!lineOfSight(e,p)){
   // Navigation is deterministic; combat tactics remain under the existing neural policy.
   const pace=(e.kind==='wraith'?2.8:e.boss?2.1:e.kind==='spitter'?1.4:1.85)*(e.slow>0?.5:1);
   if(pursueCrypt(e,p,dt,pace,e.boss?24:28))e.pathSteps=(e.pathSteps??0)+1;
   continue;
  }
  e.routeWaypoint=null;
  const oldX=e.x,oldZ=e.z;const act=enemyIntent(e,p);if(act==='attack'){e.wind=e.boss?(bossPhase(e)===2?.85:1.05):e.kind==='brute'?.8:e.kind==='wraith'?.4:.55;e.windReach=attackRadius(e);e.windDamage=e.boss?(bossPhase(e)===2?24:19):e.kind==='brute'?17:e.kind==='spitter'?9:e.kind==='wraith'?8:11;continue;}
  if(act==='withdraw'&&d>0&&d<15){e.x=clamp(e.x+(e.x-p.x)/d*2.6*dt,-28,28);e.z=clamp(e.z+(e.z-p.z)/d*2.6*dt,-28,28);}
  if(act==='chase'&&d>0&&d<15){const speed=e.kind==='brute'?1.2:e.kind==='spitter'?1.4:e.kind==='wraith'?2.8:e.boss?2.1:1.85;e.x+= (p.x-e.x)/d*speed*dt*(e.slow>0?.5:1);e.z+=(p.z-e.z)/d*speed*dt*(e.slow>0?.5:1);}
  if(s.crypt){const nx=e.x,nz=e.z;e.x=oldX;e.z=oldZ;moveCrypt(e,nx,nz)}
 }
 if(p.hp<=0){s.ended=true;note(s,'You fell. Begin a new expedition.');}
}
// Combat state is encounter-local and never stored in character profiles.
const combat=new WeakMap();
function state(s){let c=combat.get(s.player);if(!c){c={rng:(s.seed^0x9e3779b9)>>>0,history:[],elements:[],chain:0,lastStrike:-100,aim:null,element:'arcane',pending:null,impact:null};combat.set(s.player,c)}return c}
const random=c=>{c.rng=(Math.imul(c.rng,1664525)+1013904223)>>>0;return c.rng/4294967296};
export const RARITY=Object.freeze(['Common','Tempered','Runic','Mythic']);
export function equipmentRarity(s,id=s.player.weapons[s.player.style]){return s.player.rarity?.[id]??0}
export function setAim(s,x,z){const c=state(s);if(x===null&&z===null){c.aim=null;cancelAttack(s);return true}if(!Number.isFinite(x)||!Number.isFinite(z)||Math.hypot(x,z)<.001)return false;const n=Math.hypot(x,z);c.aim={x:x/n,z:z/n};cancelAttack(s);return true}
export function setElement(s,element){if(!['arcane','frost','ember'].includes(element))return false;state(s).element=element;cancelAttack(s);return true}
export function aimState(s){const c=state(s);return {aim:c.aim?{...c.aim}:null,element:c.element}}
function inArc(p,e,aim){if(!aim)return true;const d=dist(p,e);return d<.001||((e.x-p.x)*aim.x+(e.z-p.z)*aim.z)/d>=Math.cos(Math.PI/3)}
// Deterministic spoils for local single-player; no arena rewards, no purchases.
function awardRarity(s,weapon,e){if(s.arena||!weapon)return;const rank=e.id%17===16?3:e.id%7===6?2:e.id%3===2?1:0;s.player.rarity??={};if(rank>equipmentRarity(s,weapon)){s.player.rarity[weapon]=rank;note(s,RARITY[rank]+' '+weapon+' recovered!')}}
export const CRIT_CHANCE=.15,CRIT_MULTIPLIER=1.65,BUFFER=.18;
export function combatReport(s){const x=state(s).impact;return x?structuredClone(x):null}
function perform(s,area=false){
 const p=s.player;if(s.ended||p.cool>0||p.dodge>0||!Object.hasOwn(STYLES,p.style))return false;
 const weapon=p.weapons[p.style],w=WEAPONS[weapon]??STYLES[p.style],style=p.style;
 const stamina=area&&style==='melee'?20:0,mana=area&&style==='magic'?Math.max(14,w.cost):w.cost,arrows=style==='range'?(area?3:1):0;
 if(p.mana<mana||p.arrows<arrows||p.stamina<stamina)return false;
 const c=state(s),aim=c.aim,element=style==='magic'?c.element:'arcane';
 const live=s.enemies.filter(e=>e.hp>0),ordered=live.filter(e=>dist(e,p)<=w.reach&&inArc(p,e,aim)&&(!s.crypt||lineOfSight(p,e))).sort((a,b)=>dist(a,p)-dist(b,p)||a.id-b.id);
 const primary=ordered[0],center=area&&style==='melee'?p:primary;if(!center)return false;
 const radius=area?(style==='melee'?3.2:2.8):0;
 const targets=area?live.filter(e=>dist(e,center)<=radius&&(!s.crypt||lineOfSight(center,e)&&lineOfSight(p,e))&&(!aim||style!=='melee'||inArc(p,e,aim))).sort((a,b)=>dist(a,center)-dist(b,center)||a.id-b.id).slice(0,5):primary?[primary]:[];
 if(!targets.length)return false;
 p.cool=w.cool*(area?1.6:1);p.mana-=mana;p.arrows-=arrows;p.stamina-=stamina;
 c.pending=null;c.history.push(style);if(c.history.length>8)c.history.shift();c.elements.push(element);if(c.elements.length>8)c.elements.shift();
 c.chain=s.time-c.lastStrike<=2.2?c.chain+1:1;c.lastStrike=s.time;const chain=c.chain>=3;if(chain)c.chain=0;
 const crit=random(c)<CRIT_CHANCE,hits=[];const baseDamage=w.damage+p.gear*3+(level(p.xp[style])-1)*2+Math.min(8,Math.floor((level(p.xp[weapon]??0)-1)/2))+2*(p.refinements[weapon]??0)+2*equipmentRarity(s,weapon)+(talent(p,0)&&classStyle[p.classId]===style?2:0);
 for(const e of targets){
  const advantage=(style==='melee'&&e.kind==='spitter'||style==='range'&&e.kind==='walker'||style==='magic'&&e.kind==='brute')?1.3:1;
  const combo=element==='ember'&&(e.frostUntil??0)>s.time;if(combo)e.frostUntil=0;
  if(element==='frost'){e.frostUntil=s.time+4;e.slow=Math.max(e.slow??0,2.5)}
  const guarding=e.boss&&e.neural==='guard'&&e.wind<=0&&e.cool<=0;
  const dmg=Math.max(1,Math.round(baseDamage*advantage*(area?.8:1)*(crit?CRIT_MULTIPLIER:1)*(element==='frost'?.85:1)*(combo?1.5:1)*(guarding?.7:1)*(chain?1.2:1)*(area&&talent(p,1)&&classStyle[p.classId]===style?1.15:1)*(equipmentRarity(s,weapon)>=2&&combo?1.1:1)));
  const actual=Math.min(e.hp,dmg);e.hp=Math.max(0,e.hp-dmg);e.flash=crit?.28:.18;hits.push({id:e.id,x:e.x,z:e.z,damage:actual,critical:crit,combo,guarding});
  if(e.hp===0){if(e.kind==='rival')note(s,e.boss?'The Thorn Warden falls. Return to grove.':'Training rival defeated. Return to grove.');else{p.kills++;p.gold+=5;awardRarity(s,weapon,e);gain(p,style,24);if(weapon)gain(p,weapon,24);note(s,'Undead defeated +5 gold')}}
 }
 gain(p,style,6);if(weapon)gain(p,weapon,6);
 c.impact={style,area,critical:crit,radius,x:center.x,z:center.z,aim:aim?{...aim}:null,element,chain,hits};note(s,(crit?'Critical! ':'')+(area?'Surge':'Strike')+' · '+hits.length+' target(s) · '+hits.reduce((n,h)=>n+h.damage,0)+' damage');
 return true;
}
export function attack(s){return perform(s)}
export function surge(s){return perform(s,true)}
export function cancelAttack(s){state(s).pending=null}
export function requestAttack(s,area=false){const p=s.player,c=state(s);if(s.ended||p.dodge>0)return false;if(p.cool===0)return perform(s,area);if(p.cool<=BUFFER)c.pending={area,until:s.time+BUFFER,style:p.style,weapon:p.weapons[p.style]};return false}
export function flushAttack(s){const p=s.player,c=state(s),q=c.pending;if(!q)return false;if(s.ended||p.dodge>0||s.time>q.until||p.style!==q.style||p.weapons[p.style]!==q.weapon){c.pending=null;return false}if(p.cool>0)return false;c.pending=null;return perform(s,q.area)}
// Existing ONNX logits remain the decision basis; bounded encounter-only adaptation.
export function adaptRival(s,e,values){
 if(!Array.isArray(values)||values.length!==4||!values.every(Number.isFinite))return null;
 const actions=['approach','strike','withdraw','guard'],lo=Math.min(...values),span=Math.max(...values)-lo;
 if(!e.boss)return actions[values.indexOf(Math.max(...values))];
 const history=state(s).history,counts=['melee','range','magic'].map(k=>history.filter(h=>h===k).length);
 const dominant=history.length>=3&&Math.max(...counts)/history.length>=.6?['melee','range','magic'][counts.indexOf(Math.max(...counts))]:null;
 const scores=values.map(v=>span?(v-lo)/span:0);
 if(dominant)scores[dominant==='melee'?2:dominant==='range'?0:3]+=.35;
 const elemental=state(s).elements.slice(-4);if(elemental.filter(x=>x==='ember').length>=3)scores[3]+=.25;if(elemental.filter(x=>x==='frost').length>=3)scores[0]+=.25;
 // During post-slam recovery the boss cannot guard, guaranteeing a punish window.
 if(e.cool>0)scores[3]=-1;
 let action=actions[scores.indexOf(Math.max(...scores))];
 if(action==='guard'||action==='withdraw'){e.defensiveDecisions=(e.defensiveDecisions??0)+1;if(e.defensiveDecisions>=3){action=dist(e,s.player)<=attackRadius(e)-.25?'strike':'approach';e.defensiveDecisions=0}}
 else e.defensiveDecisions=0;
 e.adaptation=(dominant??'observing')+(elemental.filter(x=>x==='ember').length>=3?' / ember':elemental.filter(x=>x==='frost').length>=3?' / frost':'');return action;
}
export function interact(s){
 if(s.ended||s.arena)return false;const p=s.player,n=s.npc;
 if(dist(p,n)<3){
  n.met=true;
  if(n.quest==='unstarted'){n.quest='active';n.memory.push('accepted');note(s,'Mira: Clear three undead to protect the grove.');}
  else if(n.quest==='active'&&p.kills>=3){n.quest='complete';n.memory.push('protected_grove');p.gold+=30;p.herbs+=3;note(s,'Mira remembers your help. Quest complete!');}
  else note(s,n.quest==='complete'?'Mira: You kept your promise.':'Mira: Stay alert for the windup.');
  return true;
 }
 return gather(s);
}
// Explicit gathering avoids NPC interaction taking priority at overlapping locations.
export function gather(s,kind=null){if(!s?.player||s.ended||s.arena||!(kind===null||kind==='wood'||kind==='ore'))return false;const p=s.player;
 const t=s.trees.filter(t=>t.stock&&dist(t,p)<2.4&&(kind===null||t.kind===kind)).sort((a,b)=>dist(a,p)-dist(b,p))[0];if(!t)return false;t.stock--;p[t.kind]++;if(t.kind==='wood')p.gatheredWood++;else p.gatheredOre++;gain(p,'gather',15);gain(p,t.kind==='wood'?'woodcutting':'mining',15);note(s,'Gathered '+t.kind);return true;
}
export function craft(s){const p=s.player;if(s.ended||s.arena||p.wood<2||p.ore<2||p.gear>=5)return false;p.wood-=2;p.ore-=2;p.gear++;gain(p,'craft',40);gain(p,'smithing',40);note(s,'Equipment upgraded');return true;}
export function heal(s){const p=s.player;if(s.ended||p.herbs<1||p.hp===100)return false;p.herbs--;p.hp=Math.min(100,p.hp+35);gain(p,'healing',15);note(s,'Restored health');return true;}
export function nextWave(s){if(s.ended||s.arena||s.enemies.some(e=>e.hp>0))return false;for(let i=0;i<6;i++){let id=s.nextId++;s.enemies.push(spawn(id,10+i%3*3,id*2.399));}s.enemies=s.enemies.filter(e=>e.hp>0);s.player.arrows+=15;note(s,'A new wave approaches.');return true;}

export function startDuel(s){if(s.ended||s.arena)return false;cancelAttack(s);s.arena=structuredClone(s);combat.delete(s.player);const p=s.player,id=s.nextId++;s.enemies=[{id,x:clamp(p.x+5,-27,27),z:p.z,hp:80,max:80,kind:'rival',wind:0,cool:0,flash:0,neural:null}];note(s,'The neural rival enters the arena.');return true;}

export function leaveDuel(s){if(!s.arena)return false;const saved=s.arena;for(const k of Object.keys(s))delete s[k];Object.assign(s,saved);note(s,'Returned to the grove. Training results did not change expedition progress.');return true;}

export function startBoss(s){if(!startDuel(s))return false;const e=s.enemies[0];e.boss=true;e.hp=e.max=180;const p=s.player;for(const z of [-1.1,1.1])s.enemies.push({id:s.nextId++,x:clamp(e.x+.5,-27,27),z:clamp(p.z+z,-27,27),hp:38,max:38,kind:'wraith',wind:0,cool:0,flash:0});note(s,'Thorn Warden trial: defeat the boss and its wraiths.');return true}

// Separate bounded dungeon training encounter; exiting restores the grove.
export function startCrypt(s){if(!startBoss(s))return false;s.crypt=true;const boss=s.enemies[0];boss.hp=boss.max=220;boss.crypt=true;for(const z of [-2,2])s.enemies.push({id:s.nextId++,x:clamp(s.player.x+4,-27,27),z:clamp(s.player.z+z,-27,27),hp:45,max:45,kind:'spitter',wind:0,cool:0,flash:0});Object.assign(s.player,{x:-11,z:-9});for(const [i,foe] of s.enemies.entries()){const pos=[[11,9],[-8,-9],[-9,-7],[0,0],[0,3]][i];[foe.x,foe.z]=pos}note(s,'The Hollow Crypt: traverse three chambers and defeat the Warden and its four sentinels.');return true}
