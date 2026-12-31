# Athena + experimental-ai Owner Chat Bridge

This branch connects the Athena-style owner-only chat interface to the experimental-ai cognitive state so you can talk to the system while it continues to advance itself.

## What was added

- `supabase/functions/cognitive-owner-chat/index.ts`  
  Owner-only Edge Function that:
  - Verifies the authenticated user is `contact@sentiencebridge.org` with a confirmed email.
  - Loads the current cognitive state snapshot from Postgres.
  - Runs the existing `converse()` logic from `cognitive-native-conversation.mjs`.
  - Returns the answer, updated context, and sources.

- `owner-chat.html`  
  Minimal browser UI that uses the same owner-email auth pattern as the earlier Athena chat and calls the new function.

## What you still need to do

1. Deploy the Edge Function to your Supabase project (the one previously used by Athena).
2. Confirm the function can read the `cognitive_private.state` snapshot (service role + schema access or an RPC).
3. Update the Supabase URL and anon key in `owner-chat.html` if they differ from the placeholders.
4. Keep the experimental-ai cognitive worker running (or schedule it) so the state continues to be updated by the self-teaching loop.
5. Optional: uncomment the memory-write section in the function if you want chat exchanges to be stored for later reflection by the worker.

The self-teaching loop (curiosity → research → memory → metacognition → reasoning journal) remains on the `experimental-ai` branch and shares the same Postgres state. Once the function is deployed, the owner chat and the autonomous worker are connected.

## Security notes

- Owner email is hard-checked.
- Service role key must stay server-side only.
- No changes were made to production auth settings or public site files.
