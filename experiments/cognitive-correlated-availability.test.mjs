import test from 'node:test';import assert from 'node:assert/strict';
import {availabilityMasks,planCorrelated} from './cognitive-correlated-availability.mjs';
const menu=[{id:'a',cost:.02,availability:.8},{id:'b',cost:.02,availability:.6},{id:'c',cost:.02,availability:.4}];
test('every mixture preserves marginals',()=>{for(const rho of [0,.5,.9,1]){const m=availabilityMasks(menu,rho);for(const a of menu)assert.ok(Math.abs(m.filter(r=>r.returns[a.id]).reduce((s,r)=>s+r.p,0)-a.availability)<1e-10);}});
test('failure reveals shared outage',()=>{const m=availabilityMasks(menu,1);assert.equal(m.filter(r=>!r.returns.a&&r.returns.b).length,0);});
test('zero query budget and invariant',()=>{const worlds=[{p:1,assessment:'x',assumptions:{a:'A',b:'B',c:'C'}}];assert.equal(planCorrelated(worlds,['A','B','C'],menu,.5,3).value,1);assert.equal(planCorrelated([...worlds,{...worlds[0],assessment:'y'}],[],menu,.5,0).value,0);});
test('correlation changes conditional future success',()=>{const ws=[];for(const a of ['A','B'])for(const b of ['A','B'])for(const c of ['A','B'])ws.push({p:.125,assessment:a+b+c,assumptions:{a,b,c}});const p=planCorrelated(ws,['A','B'],menu,.9,3);assert.ok(p.id);const node=p.actions.find(x=>x.id===p.id);const next=node.branches[0].plan.actions[0];assert.ok(Math.abs(next.p-menu.find(a=>a.id===next.id).availability)>1e-3);});
