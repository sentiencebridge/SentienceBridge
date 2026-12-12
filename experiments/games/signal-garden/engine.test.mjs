import {test} from 'node:test';import assert from 'node:assert/strict';import {newGame,move,path,reachable} from './engine.mjs';
const dir=(a,b)=>({1:'right','-1':'left',9:'down','-9':'up'})[b-a];
test('1000 seeded worlds are solvable and deterministic',()=>{for(let s=0;s<1000;s++){let g=newGame(s);assert.deepEqual(g,newGame(s));assert.equal(g.walls.length,18);assert.equal(new Set(g.goals).size,3);assert.ok([...g.goals,80].every(x=>reachable(g.walls).has(x)));for(const t of [...g.goals,80])for(const next of path(g,t))g=move(g,dir(g.pos,next));assert.ok(g.won);assert.equal(g.collected.length,3);assert.equal(move(g,'left'),g);}});
test('bounds and invalid seed',()=>{let g=newGame(17);assert.equal(move(g,'up'),g);assert.equal(move(g,'left'),g);assert.throws(()=>newGame(-1));assert.throws(()=>newGame(1.5));});
test('exit alone cannot win',()=>{let g=newGame(17);g={...g,pos:79,collected:[]};assert.equal(move(g,'right').won,false);});
