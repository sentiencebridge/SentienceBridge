# Athena + experimental-ai Living Loop Bridge

## Concurrency protection (added)

The cognitive worker workflow on this branch now performs a **merge-aware write**:

1. Loads the snapshot.
2. Runs the normal worker cycle.
3. Re-reads the latest snapshot from the database.
4. Unions the memory arrays (by timestamp + text prefix) so any owner-chat entries that arrived during the run are preserved.
5. Keeps the newest 500 memories.
6. Bumps a simple `version` field.
7. Writes the merged snapshot back.

This prevents the classic race where a full snapshot replace from the worker erases a concurrent chat write-back.

## Still required on the Supabase side

- The live Version 11 function should continue using the append RPC for chat turns.
- For stronger guarantees, add an optimistic version check inside `cognitive_owner_memory_append` and the worker write path (WHERE version = expected).
- Until that exists, the merge above is the practical protection.

## Testing still needed

- Authenticated end-to-end chat with `writeBack: true`.
- Concurrent worker run + chat append.
- Verify memory count and specific entries survive.

Do not treat the concurrency protection as fully proven until those tests pass.
