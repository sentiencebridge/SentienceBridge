// Experimental, read-only evidence graph. Not wired into production.
// Only explicit "X is Y" / "X causes Y" sentences become edges.
// Co-occurrence and synonym matches are not evidence of a relationship.
export function buildEvidenceGraph(memories, limit = 200) {
  const edges = [];
  const seen = new Set();
  for (const [index, memory] of memories.slice(0, limit).entries()) {
    const text = typeof memory?.text === "string" ? memory.text : "";
    for (const sentence of text.split(/(?<=[.!?])\s+/).slice(0, 40)) {
      const match = sentence.trim().match(/^([A-Za-z][A-Za-z -]{1,60}?)\s+(is|are|causes|supports|contradicts)\s+([A-Za-z][A-Za-z -]{1,80}?)[.!?]?$/i);
      if (!match) continue;
      const [, subject, predicate, object] = match;
      const normalize = s => s.trim().toLowerCase().replace(/\s+/g, " ");
      const s = normalize(subject), o = normalize(object), p = normalize(predicate);
      if (s === o || /^(it|this|that|they|we|i|you)$/.test(s)) continue;
      const key = [index, s, p, o].join("|");
      if (seen.has(key)) continue;
      seen.add(key);
      edges.push({ subject: s, predicate: p, object: o, evidence: { memoryIndex: index, quote: sentence.trim(), source: memory.source ?? null } });
      if (edges.length >= limit) return edges;
    }
  }
  return edges;
}

export function findEvidencePaths(edges, start, end, maxPaths = 10) {
  const normalize = s => String(s).trim().toLowerCase();
  const from = normalize(start), to = normalize(end);
  const paths = [];
  for (const first of edges.filter(e => e.subject === from)) {
    if (first.object === to) paths.push([first]);
    for (const second of edges.filter(e => e.subject === first.object && e.object === to)) {
      if (first.evidence.memoryIndex === second.evidence.memoryIndex) continue;
      paths.push([first, second]);
    }
    if (paths.length >= maxPaths) break;
  }
  return paths.slice(0, maxPaths);
}

/**
 * Flag explicit opposing claims about the same subject/object pair.
 * A flag requests review; it does not decide which source is correct.
 */
export function findContradictions(edges) {
  const opposites = new Map([["supports", "contradicts"], ["contradicts", "supports"]]);
  const flags = [];
  const seen = new Set();
  for (const edge of edges) {
    const opposite = opposites.get(edge.predicate);
    if (!opposite) continue;
    for (const other of edges) {
      if (other.predicate !== opposite || edge.subject !== other.subject || edge.object !== other.object) continue;
      if (edge.evidence.memoryIndex === other.evidence.memoryIndex) continue;
      const key = [edge.subject, edge.object, ...[edge.evidence.memoryIndex, other.evidence.memoryIndex].sort((a,b)=>a-b)].join("|");
      if (seen.has(key)) continue;
      seen.add(key);
      flags.push({ subject: edge.subject, object: edge.object, evidence: [edge.evidence, other.evidence], status: "conflicting-evidence" });
    }
  }
  return flags;
}

/** Never present a multi-hop association as a proven causal conclusion. */
export function describeEvidencePath(path) {
  if (!Array.isArray(path) || path.length === 0 || path.length > 2) return null;
  return {
    relation: path.map(edge => ({ subject: edge.subject, predicate: edge.predicate, object: edge.object })),
    evidence: path.map(edge => edge.evidence),
    certainty: path.length === 1 ? "explicit-source-claim" : "possible-indirect-connection",
    caveat: path.length === 2 ? "Two source claims form a path; the combined conclusion is not independently established." : "This is a source claim, not an independently verified fact."
  };
}
