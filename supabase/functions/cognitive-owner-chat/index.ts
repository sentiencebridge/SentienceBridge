import { createClient } from 'https://esm.sh/@supabase/supabase-js@2';

// Minimal owner-only chat bridge.
// Loads the experimental-ai cognitive state snapshot and runs the existing converse() logic.
// Auth is restricted to the verified owner email.

const OWNER_EMAIL = 'contact@sentiencebridge.org';

const supabase = createClient(
  Deno.env.get('SUPABASE_URL') ?? '',
  Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? '',
  { auth: { persistSession: false } }
);

Deno.serve(async (req) => {
  if (req.method !== 'POST') {
    return new Response('Method not allowed', { status: 405 });
  }

  const authHeader = req.headers.get('Authorization');
  if (!authHeader?.startsWith('Bearer ')) {
    return new Response('Missing or invalid Authorization header', { status: 401 });
  }

  const token = authHeader.slice(7);
  const { data: { user }, error: authError } = await supabase.auth.getUser(token);

  if (authError || !user || user.email !== OWNER_EMAIL || !user.email_confirmed_at) {
    return new Response('Unauthorized', { status: 403 });
  }

  let body;
  try {
    body = await req.json();
  } catch {
    return new Response('Invalid JSON', { status: 400 });
  }

  const question = typeof body.question === 'string' ? body.question.trim() : '';
  const context = body.context && typeof body.context === 'object' ? body.context : {};

  if (!question) {
    return new Response('Missing question', { status: 400 });
  }

  // Load current cognitive state snapshot
  // Adjust table/schema if your private schema differs
  const { data: stateRow, error: stateError } = await supabase
    .rpc('get_cognitive_state') // or direct query if you expose a function
    .single();

  // Fallback: if no RPC, use a direct query (requires service role + schema access)
  // const { data: stateRow, error: stateError } = await supabase
  //   .from('state')
  //   .select('snapshot')
  //   .eq('slot', 'primary')
  //   .single();

  if (stateError || !stateRow?.snapshot) {
    console.error('State load failed', stateError);
    return new Response('Cognitive state unavailable', { status: 500 });
  }

  const state = stateRow.snapshot;

  // Dynamic import of the existing conversation module from the repo
  // (You may need to adjust the relative path or vendor the module)
  const { converse } = await import('../../../cognitive-native-conversation.mjs');

  const result = converse(state, question, { context });

  // Optional: persist the exchange back into memory so the worker can later reflect on it.
  // Uncomment and adapt once you confirm the write path.
  /*
  if (Array.isArray(state.memory)) {
    state.memory.push({
      text: `Owner: ${question}\nCognitive Lab: ${result.text}`,
      source: 'owner-chat',
      time: new Date().toISOString()
    });
    state.memory = state.memory.slice(-500);
    // await supabase.rpc('update_cognitive_state', { snapshot: state });
  }
  */

  return new Response(JSON.stringify({
    answer: result.text,
    context: result.context ?? {},
    sources: result.sources ?? [],
    known: !!result.known
  }), {
    headers: { 'Content-Type': 'application/json' }
  });
});
