import { createClient } from 'https://esm.sh/@supabase/supabase-js@2';

// Owner-only chat bridge with optional write-back.
// Designed as a careful upgrade path for the existing live Version 10.
// Does not replace Version 10 until explicitly deployed.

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
  const writeBack = body.writeBack === true; // explicit opt-in

  if (!question) {
    return new Response('Missing question', { status: 400 });
  }

  // Load current cognitive state
  // Prefer the protected path used by Version 10; fallback shown for clarity
  const { data: stateRow, error: stateError } = await supabase
    .from('state') // adjust schema/table if needed (cognitive_private.state)
    .select('snapshot')
    .eq('slot', 'primary')
    .single();

  if (stateError || !stateRow?.snapshot) {
    console.error('State load failed', stateError);
    return new Response('Cognitive state unavailable', { status: 500 });
  }

  const state = stateRow.snapshot;

  // Use existing conversation logic
  const { converse } = await import('https://raw.githubusercontent.com/sentiencebridge/SentienceBridge/athena-experimental-bridge/cognitive-native-conversation.mjs');
  const result = converse(state, question, { context });

  // Optional write-back of the exchange into memory
  // Only happens when explicitly requested and state.memory is an array
  if (writeBack && Array.isArray(state.memory)) {
    const entry = {
      text: `Owner: ${question}\nCognitive Lab: ${result.text}`,
      source: 'owner-chat',
      time: new Date().toISOString(),
      known: !!result.known
    };
    state.memory.push(entry);
    state.memory = state.memory.slice(-500); // same bound as worker

    // Persist updated snapshot
    const { error: updateError } = await supabase
      .from('state')
      .upsert({ slot: 'primary', snapshot: state });

    if (updateError) {
      console.error('Write-back failed', updateError);
      // Still return the answer; write-back is best-effort
    }
  }

  return new Response(JSON.stringify({
    answer: result.text,
    context: result.context ?? {},
    sources: result.sources ?? [],
    known: !!result.known,
    wroteBack: writeBack && Array.isArray(state.memory)
  }), {
    headers: { 'Content-Type': 'application/json' }
  });
});
