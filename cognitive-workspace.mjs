// Minimal shared workspace.
// Modules can write short broadcast notes; later processes can read them.
// Functional information sharing only — not a claim of global workspace consciousness.

export function ensureWorkspace(state) {
  if (!Array.isArray(state.workspace)) {
    state.workspace = [];
  }
  return state.workspace;
}

export function broadcast(state, source, message, meta = {}) {
  const ws = ensureWorkspace(state);
  const entry = {
    time: new Date().toISOString(),
    source: String(source || 'unknown'),
    message: String(message || '').slice(0, 500),
    cycle: Number(state.cycle) || 0,
    ...meta
  };
  ws.push(entry);
  // Keep the workspace bounded
  if (ws.length > 100) {
    state.workspace = ws.slice(-100);
  }
  return entry;
}

export function readWorkspace(state, limit = 10) {
  const ws = ensureWorkspace(state);
  return ws.slice(-limit);
}

export function getWorkspaceSummary(state) {
  const recent = readWorkspace(state, 5);
  if (!recent.length) return 'Workspace is empty.';
  return recent.map(e => `[${e.source}] ${e.message}`).join(' | ');
}
