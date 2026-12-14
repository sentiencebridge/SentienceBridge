import {pathToFileURL} from 'node:url';import {resolve} from 'node:path';import {readFileSync} from 'node:fs';
const {routeDistance,walkable}=await import(pathToFileURL(resolve(process.argv[2],'experiments/games/ashgrove/crypt-v73.mjs')).href);
const tiles=Array.from({length:9},(_,i)=>({x:-14+i,z:-9}));const origin={x:-10,z:-9};if(!tiles.every(t=>walkable(t.x,t.z)))throw Error('invalid tiles');
const input=JSON.parse(readFileSync(0,'utf8'));let valid=0,correct=0,distanceCorrect=0;
for(const row of input){const target=tiles[row.symbol],actual=tiles[row.truth];const distance=routeDistance(origin,target);valid+=Number(Number.isFinite(distance));correct+=Number(row.symbol===row.truth);distanceCorrect+=Number(distance===routeDistance(origin,actual))}
console.log('KRONOS_APP '+JSON.stringify({n:input.length,valid_routes:valid,correct_destination:correct,correct_distance:distanceCorrect,authorized_actions:0}));
