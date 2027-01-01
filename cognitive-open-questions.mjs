// Open-questions loop helpers.
// Captures knowledge gaps from conversation and tracks research attempts.
// Functional only — not a claim of understanding.

export function ensureOpenQuestions(state) {
  if (!Array.isArray(state.openQuestions)) {
    state.openQuestions = [];
  }
  return state.openQuestions;
}

export function addOpenQuestion(state, question, origin = 'owner-chat') {
  const qs = ensureOpenQuestions(state);
  const text = String(question || '').trim().slice(0, 500);
  if (!text) return null;

  // Deduplicate by normalized text
  const norm = text.toLowerCase().replace(/\s+/g, ' ');
  const existing = qs.find(q => (q.text || '').toLowerCase().replace(/\s+/g, ' ') === norm);
  if (existing) {
    existing.lastSeen = new Date().toISOString();
    existing.timesSeen = (existing.timesSeen || 1) + 1;
    return existing;
  }

  const entry = {
    id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
    text,
    origin,
    created: new Date().toISOString(),
    lastSeen: new Date().toISOString(),
    timesSeen: 1,
    attempts: 0,
    lastAttemptCycle: null,
    outcome: 'pending',
    lastOutcomeNote: null
  };
  qs.push(entry);
  // Bound the list
  if (qs.length > 100) {
    state.openQuestions = qs.slice(-100);
  }
  return entry;
}

export function getNextOpenQuestion(state, currentCycle, cooldownCycles = 5) {
  const qs = ensureOpenQuestions(state);
  const eligible = qs.filter(q => {
    if (q.outcome === 'resolved' || q.outcome === 'unresearchable') return false;
    if (q.attempts >= 5) return false; // hard attempt limit
    if (q.lastAttemptCycle != null && (currentCycle - q.lastAttemptCycle) < cooldownCycles) return false;
    return true;
  });
  // Prefer least-attempted, then oldest
  eligible.sort((a, b) => (a.attempts - b.attempts) || (a.created.localeCompare(b.created)));
  return eligible[0] || null;
}

export function recordResearchAttempt(state, questionId, cycle, outcome, note = '') {
  const qs = ensureOpenQuestions(state);
  const q = qs.find(x => x.id === questionId);
  if (!q) return null;
  q.attempts = (q.attempts || 0) + 1;
  q.lastAttemptCycle = cycle;
  q.outcome = outcome || 'unresolved';
  q.lastOutcomeNote = String(note || '').slice(0, 300);
  q.lastAttempted = new Date().toISOString();
  return q;
}
