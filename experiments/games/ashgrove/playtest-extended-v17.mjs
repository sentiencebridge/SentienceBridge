// Bounded simulated opening quest. No direct game-state edits.
import {fresh,tick,attack,interact,explore,heal,craft,chooseClass,LANDMARKS,dist,equipWeapon,classAbility,WEAPONS,gather,claimBounty,trade,profession,startDuel,leaveDuel,nextWave} from './engine-v41.mjs';
import {questProgress} from './quest-save-v54.mjs';
const dirs=[[1,0],[-1,0],[0,1],[0,-1]];
export function run(cls,mode,seed=17){let s=fresh(seed),q=questProgress(s),actions=0,misses=0,minHP=100,stage='accept',abilities=0,restores=0,arenaRestored=false,arenaWon=false,arenaBefore=null,waveStarted=false,waveRestored=false,waveBefore=null,wavesCleared=0;chooseClass(s,cls);equipWeapon(s,({guardian:'sword',ranger:'bow',arcanist:'staff',druid:'spear',necromancer:'staff'})[cls]);
 const move=(t,away=false)=>{const p=s.player;const d=dirs.slice().sort((a,b)=>(away?-1:1)*(Math.hypot(p.x+a[0]*2.4-t.x,p.z+a[1]*2.4-t.z)-Math.hypot(p.x+b[0]*2.4-t.x,p.z+b[1]*2.4-t.z)))[0];for(let i=0;i<5;i++)tick(s,.1,{x:d[0],z:d[1],dodge:away&&i===0});};
 const strike=()=>{if(!attack(s))misses++;for(let i=0;i<6;i++)tick(s,.1,{});};
 for(;actions<4000&&!s.ended;actions++){
 const p=s.player;minHP=Math.min(minHP,p.hp);
 if(p.herbs&&p.hp<=(mode==='aggressive'?40:mode==='sustainable'?80:mode==='balanced'?65:mode==='adaptive'?((cls==='ranger'||cls==='druid')?85:60):75)){heal(s);continue;}
 if(stage==='accept'){if(dist(p,s.npc)<3){interact(s);stage='combat';}else move(s.npc);continue;}
 if(stage==='combat'){if(p.kills>=3){stage='return';continue;}const e=s.enemies.filter(e=>e.hp>0).sort((a,b)=>dist(p,a)-dist(p,b))[0];if(!e)break;
 if(p.abilityCool===0&&(cls==='druid'?p.hp<=(mode==='class_aware'||mode==='balanced'||mode==='adaptive'||mode==='sustainable'?90:80):dist(p,e)<=5)){if(classAbility(s))abilities++;}
 if((mode==='class_aware'||mode==='balanced'||mode==='adaptive'||mode==='sustainable')&&cls==='ranger'&&dist(p,e)<2.7&&p.stamina>=15){move(e,true);continue;}
 if((mode==='class_aware'||mode==='balanced'||mode==='adaptive'||mode==='sustainable')&&cls==='druid'&&e.wind>0&&dist(p,e)<3.5){move(e,true);continue;}
 if(mode!=='aggressive'&&e.wind>0&&dist(p,e)<(e.kind==='spitter'?5.5:2.1)){move(e,true);continue;}
 if((mode==='adaptive'||mode==='sustainable')&&e.wind>0&&dist(p,e)<4){move(e,true);continue;}if(dist(p,e)<=WEAPONS[p.weapons[p.style]].reach)strike();else move(e);continue;}
 if(stage==='return'){if(dist(p,s.npc)<3){interact(s);q.claim('grove');const checkpoint=q.save();s=structuredClone(checkpoint.state);q=questProgress(s,checkpoint.ledger);restores++;stage='survey';}else move(s.npc);continue;}
 if(stage==='survey'){const l=LANDMARKS.find(l=>!s.discoveries.includes(l.id));if(!l){stage='claimSurvey';continue;}if(dist(p,l)<=2.5)explore(s);else move(l);continue;}
 if(stage==='claimSurvey'){if(dist(p,s.npc)<3){q.claim('survey');const checkpoint=q.save();s=structuredClone(checkpoint.state);q=questProgress(s,checkpoint.ledger);restores++;stage='artisan';}else move(s.npc);continue;}
 if(stage==='artisan'){if(p.gear>=2){stage='claimArtisan';continue;}if(p.wood>=2&&p.ore>=2){craft(s);continue;}const t=s.trees.filter(t=>t.stock&&t.kind===(p.wood<2?'wood':'ore')).sort((a,b)=>dist(p,a)-dist(p,b))[0];if(!t)break;if(dist(p,t)<2.4)gather(s,t.kind);else move(t);continue;}
 if(stage==='claimArtisan'){if(dist(p,s.npc)<3){q.claim('artisan');stage='bounties';continue;}else move(s.npc);continue;}
 if(stage==='bounties'){if(dist(p,s.npc)>=3){move(s.npc);continue;}claimBounty(s,'pathfinder');claimBounty(s,'artisan');if(cls==='ranger'&&p.arrows<20)trade(s,'arrows');if(p.herbs<2)trade(s,'herbs');stage='fish';continue;}
 if(stage==='fish'){if(dist(p,s.pond)>=2.5){move(s.pond);continue;}if(profession(s,'fish'))stage='cook';else tick(s,.1,{});continue;}
 if(stage==='cook'){if(dist(p,s.camp)>=2.5){move(s.camp);continue;}if(profession(s,'cook')){const checkpoint=q.save();s=structuredClone(checkpoint.state);q=questProgress(s,checkpoint.ledger);restores++;stage='plant';continue;}continue;}
 if(stage==='plant'){if(dist(p,s.garden)>=2.5){move(s.garden);continue;}if(profession(s,'plant'))stage='harvest';else break;continue;}
 if(stage==='harvest'){
 const e=s.enemies.filter(e=>e.hp>0&&dist(p,e)<12).sort((a,b)=>dist(p,a)-dist(p,b))[0];
 if(e){if(p.abilityCool===0&&(cls==='druid'?p.hp<90:dist(p,e)<=5))classAbility(s);if(e.wind>0&&dist(p,e)<(e.kind==='spitter'?5.5:2.1)){move(e,true);continue;}if(dist(p,e)<=WEAPONS[p.weapons[p.style]].reach)strike();else move(e);continue;}
 if(dist(p,s.garden)>=2.5){move(s.garden);continue;}
 if(profession(s,'harvest')){const checkpoint=q.save();s=structuredClone(checkpoint.state);q=questProgress(s,checkpoint.ledger);restores++;stage='hunt';continue;}tick(s,.1,{});continue;}
 if(stage==='hunt'){if(p.kills>=5){stage='guardBounty';continue;}const e=s.enemies.filter(e=>e.hp>0).sort((a,b)=>dist(p,a)-dist(p,b))[0];if(!e)break;if(cls==='ranger'&&p.arrows<1){if(dist(p,s.npc)>=3){move(s.npc);continue;}if(!trade(s,'arrows'))break;continue;}if(p.abilityCool===0&&(cls==='druid'?p.hp<90:dist(p,e)<=5))classAbility(s);if(e.wind>0&&dist(p,e)<(e.kind==='spitter'?5.5:2.1)){move(e,true);continue;}if(dist(p,e)<=WEAPONS[p.weapons[p.style]].reach)strike();else move(e);continue;}
 if(stage==='guardBounty'){if(dist(p,s.npc)>=3){move(s.npc);continue;}if(!claimBounty(s,'grove_guard'))break;const checkpoint=q.save();s=structuredClone(checkpoint.state);q=questProgress(s,checkpoint.ledger);restores++;stage='arena';continue;}
 if(stage==='arena'){arenaBefore=JSON.stringify({player:s.player,bounties:s.bounties,discoveries:s.discoveries,time:s.time});if(!startDuel(s))break;stage='duel';continue;}
 if(stage==='duel'){const e=s.enemies[0];if(e.hp<=0||p.hp<35||p.arrows===0&&cls==='ranger'){arenaWon=e.hp<=0;if(!leaveDuel(s))break;arenaRestored=arenaBefore===JSON.stringify({player:s.player,bounties:s.bounties,discoveries:s.discoveries,time:s.time});if(!arenaRestored)break;stage='clearWave';continue;}if(e.wind>0&&dist(p,e)<2.1){move(e,true);continue;}if(dist(p,e)<=WEAPONS[p.weapons[p.style]].reach)strike();else move(e);continue;}
 if(stage==='clearWave'){const e=s.enemies.filter(e=>e.hp>0).sort((a,b)=>dist(p,a)-dist(p,b))[0];if(!e){wavesCleared++;if(!nextWave(s))break;waveStarted=s.enemies.length===6;const checkpoint=q.save();waveBefore=JSON.stringify(checkpoint.state);s=structuredClone(checkpoint.state);q=questProgress(s,checkpoint.ledger);waveRestored=JSON.stringify(s)===waveBefore;restores++;if(wavesCleared<4)continue;stage='done';break;}if(cls==='ranger'&&p.arrows<1){if(dist(p,s.npc)>=3){move(s.npc);continue;}if(!trade(s,'arrows'))break;continue;}if(p.abilityCool===0&&(cls==='druid'?p.hp<90:dist(p,e)<=5))classAbility(s);if(e.wind>0&&dist(p,e)<(e.kind==='spitter'?5.5:2.1)){move(e,true);continue;}if(dist(p,e)<=WEAPONS[p.weapons[p.style]].reach)strike();else move(e);continue;}
 }
 return {cls,mode,seed,stage,alive:!s.ended,hp:s.player.hp,kills:s.player.kills,quest:s.npc.quest,claimed:q.status().filter(x=>x.claimed).length,actions,misses,minHP,abilities,restores,bounties:s.bounties.length,cookedFish:s.player.cookedFish,farmingXP:s.player.xp.farming,arenaRestored,arenaWon,waveStarted,waveRestored,wavesCleared};}
const rows=[];for(const cls of ['guardian','ranger','arcanist','druid','necromancer'])for(const mode of ['aggressive','careful','class_aware','balanced','adaptive','sustainable'])for(const seed of [613,641,659,673,691])rows.push(run(cls,mode,seed));
console.log(JSON.stringify({rows,completed:rows.filter(x=>x.stage==='done'&&x.claimed===3).length},null,2));
