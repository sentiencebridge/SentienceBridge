# Living Loop Concurrent Test Checklist

Run these in order. Record actual results.

## 1. Baseline
- [ ] Note current memory count and version from `cognitive_private.state` (slot = primary).
- [ ] Confirm Version 11 of `cognitive-owner-chat` is ACTIVE.

## 2. Chat write-back alone
- [ ] Authenticated request to cognitive-owner-chat with `writeBack: true` and a unique question.
- [ ] Confirm response contains `wroteBack: true` (or equivalent success).
- [ ] Re-read snapshot and verify the new owner-chat entry exists and memory count increased by 1.

## 3. Worker alone
- [ ] Trigger the cognitive worker workflow on `athena-experimental-bridge`.
- [ ] Confirm it completes without error.
- [ ] Verify version incremented and memory count did not drop.

## 4. Concurrent test (the important one)
- [ ] Start the worker workflow.
- [ ] While it is running (or in the window before its final write), send an authenticated chat with `writeBack: true` and a distinctive marker phrase.
- [ ] After both finish, re-read the snapshot.
- [ ] Confirm:
  - The distinctive chat memory is still present.
  - Memory count >= previous + 1.
  - Version advanced.
  - No silent loss of prior memories.

## 5. Continuous operation
- [ ] Once step 4 passes, add a schedule (cron) to the worker workflow or document a reliable manual trigger cadence.
- [ ] Update `cognitive-status.json` (or a live endpoint) with cycle, memories, version, last topic, last update after a successful run.

Do not mark the living loop operational until step 4 has been observed to succeed at least once.
