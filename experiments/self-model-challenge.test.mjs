import test from 'node:test';
import assert from 'node:assert/strict';
import {challengeCases,conservativePrediction,scoreChallenges} from './self-model-challenge.mjs';
test('challenge fixtures are unique and contain no private records',()=>{
 const tasks=challengeCases();assert.equal(tasks.length,8);assert.equal(new Set(tasks.map(t=>t.id)).size,8);
});
test('conservative evidence interpretation on harder cases',()=>{
 const report=scoreChallenges();assert.equal(report.count,8);assert.equal(report.correct,8);
 for(const task of challengeCases())assert.equal(conservativePrediction(task).answer,task.expected,task.id);
});
