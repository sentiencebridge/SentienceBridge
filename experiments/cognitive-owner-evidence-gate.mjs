// Server-side integration prototype. NOT a public endpoint or an authorization check.
// Caller MUST verify the bearer JWT and owner email server-side before passing authorized=true.
// Disabled by default; no memory writes and no change to legacy retrieval.
import { analyzeOwnerMemoryState } from "./cognitive-memory-adapter.mjs";

export function evaluateOwnerEvidenceGraph({ authorized = false, enabled = false, state, query } = {}) {
  if (authorized !== true) return { status: "forbidden", graph: null };
  if (enabled !== true) return { status: "disabled", graph: null };
  if (!state || !Array.isArray(state.memory)) return { status: "unavailable", graph: null };
  const analysis = analyzeOwnerMemoryState(state, query);
  return { status: "experimental", graph: analysis.graph, paths: analysis.paths,
    contradictions: analysis.contradictions, uncertainty: analysis.uncertainty };
}
