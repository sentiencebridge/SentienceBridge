// Experimental, read-only evidence graph. Not wired into production.
// Only explicit, bounded relation sentences become edges.
// Co-occurrence and synonym matches are not evidence of a relationship.
export function buildEvidenceGraph(memories, limit = 200) {
  const edges = [];
  const seen = new Set();
  const normalize = s => s.trim().toLowerCase().replace(/\s+/g, " ");
  const weakSubjects = /^(it|this|that|they|we|i|you|there|these|those)$/i;
  const vagueObject = /^(?:more recent development|recent development|new development|important thing|something|anything|this|that|it|one|thing)$/i;
  const vagueSubject = /^(?:(?:a|an|the) )?(?:more recent development|recent development|new development|important thing|something|anything|this|that|it|one|thing)$/i;
  const relation = /^([A-Za-z][A-Za-z -]{1,60}?)\s+(is defined as|refers to|consists of|is composed of|includes|involves|is|are|causes|supports|contradicts|can support|may support|can cause|may cause)\s+((?:a|an|the)\s+)?([A-Za-z][A-Za-z -]{1,80}?)\s*[.!?]?$/i;
  for (const [index, memory] of memories.slice(0, limit).entries()) {
    const raw = typeof memory?.text === "string" ? memory.text.slice(0, 4000) : "";
    // Separate paragraphs and sentence boundaries, retaining the original quote.
    // Research memories often begin with a document title followed by a colon.
    // Strip only that heading; never treat a heading alone as a factual edge.
    const body = raw.replace(/^[^:\n]{2,100}:\s*/, "");
    const sentences = body.split(/(?<=[.!?])\s+|\n+/).slice(0, 80);
    for (const original of sentences) {
      const sentence = original.trim();
      // Permit one short, comma-delimited subject aside without treating it as a relation.
      // The complete original sentence remains the evidence quote.
      const candidate = sentence.replace(/^([A-Za-z][A-Za-z -]{1,60}?),\s+(?:a|an|the)\s+[A-Za-z][A-Za-z -]{1,60}?,\s+(?=(?:is defined as|refers to|consists of|is composed of|includes|involves|is|are|causes|supports|contradicts|can support|may support|can cause|may cause)\b)/i, "$1 ");
      // Extract only the explicit main clause before a descriptive relative clause.
      // Do not infer a separate relation from the 'which' clause.
      const mainClause = candidate.replace(/,\s+which\s+[^.!?]{1,160}[.!?]?$/i, "");
      // A causal explanation can follow an explicit claim, but it must not
      // become a second asserted graph edge without independent evidence.
      const boundedClaim = mainClause.replace(/\\s+because\\s+[^.!?]{1,160}[.!?]?$/i, "");
      const match = boundedClaim.match(relation);
      if (!match) continue;
      const [, subject, verb, article, object] = match;
      const s = normalize(subject), o = normalize(object);
      if (s === o || weakSubjects.test(s) || vagueSubject.test(s) || weakSubjects.test(o) || vagueObject.test(o)) continue;
      // Preserve modal uncertainty rather than silently upgrading a possibility to fact.
      const uncertain = /^(can|may) /i.test(verb);
      const p = normalize(verb.replace(/^(can|may) /i, ""));
      // One source cannot become multiple independent votes merely by being re-ingested.
      const source = typeof memory.source === "string" ? memory.source.trim() : "";
      const key = [source || `memory:${index}`, s, p, o, uncertain].join("|");
      if (seen.has(key)) continue;
      seen.add(key);
      edges.push({
        subject: s, predicate: p, object: o,
        modality: uncertain ? "possible" : "asserted",
        evidence: { memoryIndex: index, quote: sentence, source: memory.source ?? null }
      });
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
      if (first.evidence.memoryIndex === second.evidence.memoryIndex || (first.evidence.source && first.evidence.source === second.evidence.source)) continue;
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
      if (edge.evidence.memoryIndex === other.evidence.memoryIndex || (edge.evidence.source && edge.evidence.source === other.evidence.source)) continue;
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
    relation: path.map(edge => ({ subject: edge.subject, predicate: edge.predicate, object: edge.object, modality: edge.modality ?? "asserted" })),
    evidence: path.map(edge => edge.evidence),
    certainty: path.length === 1 && path[0].modality !== "possible" ? "explicit-source-claim" : "possible-indirect-connection",
    caveat: path.length === 2 ? "Two source claims form a path; the combined conclusion is not independently established." : "This is a source claim, not an independently verified fact."
  };
}
