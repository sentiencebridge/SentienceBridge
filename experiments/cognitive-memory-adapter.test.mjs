import { strict as assert } from "node:assert";
import { analyzeOwnerMemoryState } from "./cognitive-memory-adapter.mjs";
const state = { cycle: 10, memory: [
  { text: "Memory supports reasoning.", source: "a" },
  { text: "Reasoning supports learning.", source: "b" },
  { text: "Unrelated words together.", source: "c" }
]};
const before = JSON.stringify(state);
const result = analyzeOwnerMemoryState(state, {start:"memory", end:"learning"});
assert.equal(result.graph.memoryCount, 3);
assert.equal(result.graph.edgeCount, 2);
assert.equal(result.paths.length, 1);
assert.equal(result.paths[0].evidence.length, 2);
assert.equal(result.paths[0].certainty, "possible-indirect-connection");
assert.equal(result.baseline.productionIntegrated, false);
assert.equal(JSON.stringify(state), before);
assert.equal(analyzeOwnerMemoryState({memory:[]}, {start:"memory",end:"learning"}).paths.length, 0);
assert.match(analyzeOwnerMemoryState({memory:[]}).uncertainty, /No explicit supported path/);
console.log("Owner memory adapter fixtures passed");
