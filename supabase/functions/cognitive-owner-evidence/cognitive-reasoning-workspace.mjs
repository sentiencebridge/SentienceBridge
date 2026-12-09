// Experimental, pure reasoning workspace. No database writes or autonomous actions.
// Inputs are explicit evidence-graph edges; no co-occurrence inference.
import {findEvidencePaths, findContradictions, describeEvidencePath} from './cognitive-evidence-graph.mjs';

export function examineQuestion(edges, start, end, options = {}) {
  if (!Array.isArray(edges)) throw new TypeError('Evidence edges must be an array');
  const from = String(start ?? '').trim().toLowerCase();
  const to = String(end ?? '').trim().toLowerCase();
  if (!from || !to || from.length > 80 || to.length > 80) throw new RangeError('Provide two concepts of at most 80 characters');
  const limit = Math.max(1, Math.min(10, Number.isInteger(options.maxPaths) ? options.maxPaths : 10));
  const paths = findEvidencePaths(edges, from, to, limit).map(describeEvidencePath).filter(Boolean);
  const conflicts = findContradictions(edges).filter(flag =>
    paths.some(path => path.relation.some(edge => edge.subject === flag.subject && edge.object === flag.object)));
  const possible = paths.filter(path => path.certainty !== 'explicit-source-claim');
  const direct = paths.filter(path => path.certainty === 'explicit-source-claim');
  return {
    question: {from, to},
    status: paths.length ? 'evidence-found' : 'unsupported',
    paths,
    competingExplanations: paths.length > 1 ? paths.map((path, index) => ({
      candidate: index + 1, relation: path.relation, caveat: path.caveat
    })) : [],
    conflicts,
    uncertainty: {
      hasIndirectOrModalClaims: possible.length > 0,
      hasContradictions: conflicts.length > 0,
      assessment: !paths.length ? 'No supported path in available explicit claims.' :
        conflicts.length ? 'Conflicting source claims require human review.' :
        possible.length ? 'At least one path is indirect or qualified; do not treat as proven.' :
        'Direct source claims exist; independent verification is still required.'
    },
    evidenceSummary: {directClaims: direct.length, qualifiedPaths: possible.length, totalPaths: paths.length},
    readOnly: true
  };
}
