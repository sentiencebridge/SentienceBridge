# Athena + experimental-ai Living Loop Bridge

## Current status (Step 1 in progress)

- Live Athena chat function: `cognitive-owner-chat` Version 10 (do not overwrite yet).
- This branch contains an improved version with **optional write-back** of chat turns into the cognitive state memory.
- Write-back is opt-in (`writeBack: true` in the request body) so it can be tested safely.

## Write-back behavior

When enabled, a successful chat turn is appended to `state.memory` as:
```json
{
  "text": "Owner: <question>\nCognitive Lab: <answer>",
  "source": "owner-chat",
  "time": "<ISO timestamp>",
  "known": true/false
}
```
Memory is capped at 500 entries (same as the worker).

## Next actions to close the loop

1. Review the updated function on this branch.
2. Deploy it as a new version (or replace Version 10 only after testing) once the table/schema path is confirmed.
3. Confirm the experimental-ai worker (`.github/workflows/cognitive-worker.yml`) can still read/write `cognitive_private.state`.
4. Optionally schedule the worker so self-teaching continues automatically.
5. Add a simple telemetry view (cycle, memory count, last topic, last update).

The worker and chat now share the same state shape. Once write-back is live and the worker is running, conversations with you become part of what the system can later research and reflect on.
