// Read-only development adapter for the shape returned by cognitive_owner_memory.
// Never fetches data, writes memory, or exposes private records over HTTP.
import { buildEvidenceGraph, findEvidencePaths, findContradictions, describeEvidencePath } from "./cognitive-evidence-graph.mjs";
import { examineQuestion } from "./cognitive-reasoning-workspace.mjs";

export function analyzeOwnerMemoryState(state, query = {}, options = {}) {
  const maxMemories = Math.min(200, Math.max(1, Number(options.maxMemories) || 100));
  const raw = Array.isArray(state?.memory) ? state.memory : [];
  const memories = raw.slice(0, maxMemories).map(m => ({
    text: typeof m?.text === "string" ? m.text.slice(0, 4000) : "",
    source: typeof m?.source === "string" ? m.source : null
  }));
  const edges = buildEvidenceGraph(memories, maxMemories);
  const start = typeof query.start === "string" ? query.start.slice(0, 80) : "";
  const end = typeof query.end === "string" ? query.end.slice(0, 80) : "";
  const paths = start && end ? findEvidencePaths(edges, start, end).map(describeEvidencePath) : [];
  return {
    graph: { memoryCount: memories.length, edgeCount: edges.length },
    paths,
    workspace: start && end ? examineQuestion(edges,start,end) : null,
    contradictions: findContradictions(edges),
    // Do not turn absence of extracted edges into an assertion that no knowledge exists.
    uncertainty: paths.length ? "Graph links are claims from sources, not verified conclusions." : "No explicit supported path found by this limited extractor.",
    baseline: { legacyRetrievalUnchanged: true, productionIntegrated: false }
  };
}
