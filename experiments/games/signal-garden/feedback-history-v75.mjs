import {nextChallenge} from './adaptive-catalog-v73.mjs';
const valid=x=>Number.isInteger(x)&&x>=0&&x<=4294967295;
export function suggest(seed,tier,feedback,played=[]){if(!valid(seed)||!Array.isArray(played)||played.length>128||played.some(x=>!valid(x)))throw Error('history');const seen=new Set(played);for(let i=0;i<8;i++){const r=nextChallenge((seed+i*4099)>>>0,tier,feedback);if(!seen.has(r.seed))return r;}return null;}
