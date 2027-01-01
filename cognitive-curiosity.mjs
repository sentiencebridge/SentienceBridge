// Curiosity Engine v1
// Builds on open questions. Generates a small number of questions from internal gaps
// and ranks existing ones for the worker.
// Functional only — not a claim of genuine curiosity.

import { ensureOpenQuestions, addOpenQuestion } from './cognitive-open-questions.mjs';

export function rankOpenQuestions(state, currentCycle) {
  const qs = ensureOpenQuestions(state);
  return qs
    .filter(q => q.outcome !== 'resolved' && q.outcome !== 'unresearchable' && (q.attempts || 0) < 5)
    .map(q => {
      const age = q.lastAttemptCycle != null ? (currentCycle - q.lastAttemptCycle) : 99;
      const seen = q.timesSeen || 1;
      const ownerBonus = q.origin === 'owner-chat' ? 2 : 0;
      const uncertainty = (q.uncertainty || 0.5);
      const score = (seen * 0.3) + (age * 0.4) + (uncertainty * 2) + ownerBonus;
      return { ...q, rankScore: Math.round(score * 100) / 100 };
    })
    .sort((a, b) => b.rankScore - a.rankScore);
}

export function generateSelfQuestions(state, maxNew = 2) {
  const generated = [];
  const model = state.selfModel;
  if (!model) return generated;

  // From uncertainties in the self-model
  if (Array.isArray(model.uncertainties)) {
    for (const u of model.uncertainties.slice(0, 1)) {
      if (typeof u === 'string' && u.length > 10) {
        const q = addOpenQuestion(state, u, 'self-model-uncertainty');
        if (q) generated.push(q);
      }
    }
  }

  // From limits that look like knowledge gaps
  if (Array.isArray(model.limits) && generated.length < maxNew) {
    const gap = model.limits.find(l => /wikipedia|research|source|evidence/i.test(l));
    if (gap) {
      const q = addOpenQuestion(state, `How can I reduce this limit: ${gap}`, 'self-model-limit');
      if (q) generated.push(q);
    }
  }

  return generated.slice(0, maxNew);
}

export function getCuriositySummary(state) {
  const ranked = rankOpenQuestions(state, state.cycle || 0);
  if (!ranked.length) return 'No active open questions.';
  return ranked.slice(0, 3).map(q =>
    `[${q.rankScore}] ${q.text.slice(0, 80)} (${q.outcome}, attempts: ${q.attempts || 0})`
  ).join(' | ');
}
