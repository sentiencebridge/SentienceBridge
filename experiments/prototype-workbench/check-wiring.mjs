// Static wiring check; this does not replace actual browser acceptance.
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const html=readFileSync(new URL('./index-v3.html',import.meta.url),'utf8');
const js=readFileSync(new URL('./workbench-v3.mjs',import.meta.url),'utf8');
const ids=[...html.matchAll(/\bid=["']([^"']+)["']/g)].map(x=>x[1]);
const refs=[...new Set([...js.matchAll(/(?:\$\(|\bbind\(|\bset\()\s*['"]([^'"]+)['"]/g)].map(x=>x[1]))];
assert.equal(ids.length,new Set(ids).size,'Duplicate HTML ID');
assert.deepEqual(refs.filter(x=>!ids.includes(x)),[],'Missing literal control IDs');
for(const id of ['ash-gather-wood','ash-gather-ore','ash-equip','ash-ability','ash-dodge','athena-test','ethos-review','plan','review','export','new-signal'])assert(ids.includes(id),'Missing required control '+id);
console.log(JSON.stringify({ids:ids.length,literalReferences:refs.length,scope:'static wiring only'}));
