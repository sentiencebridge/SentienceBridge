import test from 'node:test';
import assert from 'node:assert/strict';
import {runDriftEvaluation} from './cognitive-drift-evaluation.mjs';
test('drift evaluation measures stable false alarms, detection delay and Brier scores',()=>{
 const [stable,shift,recovery]=runDriftEvaluation();
 assert.equal(stable.alerts,0);
 assert.equal(stable.firstAlertAt,null);
 assert.ok(shift.firstAlertAt>=8);
 assert.ok(shift.delay>=1);
 assert.ok(shift.adjustedBrier<shift.controlBrier);
 assert.ok(recovery.firstAlertAt>=8);
 assert.equal(recovery.finalStatus,'no-drift-detected');
});
