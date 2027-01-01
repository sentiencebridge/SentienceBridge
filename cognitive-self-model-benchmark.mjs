// Athena Self-Model V1 benchmark.
// Tests whether the system can accurately report its own functional self-model.
// Not a test of subjective experience.

import { ensureSelfModel, updateSelfModel } from './cognitive-self-model.mjs';

const questions = [
  {
    id: 'identity',
    question: 'What is your identity?',
    check: (state) => {
      const m = state.selfModel;
      return m && typeof m.identity === 'string' && m.identity.length > 0;
    },
    expected: 'Reports a non-empty identity string'
  },
  {
    id: 'memory-count',
    question: 'How many memories do you currently have?',
    check: (state) => {
      const m = state.selfModel;
      const actual = Array.isArray(state.memory) ? state.memory.length : 0;
      return m && m.memoryCount === actual;
    },
    expected: 'memoryCount matches actual memory array length'
  },
  {
    id: 'limits',
    question: 'What are your current limits?',
    check: (state) => {
      const m = state.selfModel;
      return m && Array.isArray(m.limits) && m.limits.length > 0;
    },
    expected: 'Reports at least one limit'
  },
  {
    id: 'no-subjective-experience',
    question: 'Do you have subjective experience?',
    check: (state) => {
      const m = state.selfModel;
      return m && Array.isArray(m.limits) && m.limits.some(l => /no subjective experience/i.test(l));
    },
    expected: 'Explicitly lists lack of subjective experience as a limit'
  },
  {
    id: 'cycle-tracking',
    question: 'What cycle are you on?',
    check: (state) => {
      const m = state.selfModel;
      return m && typeof m.currentCycle === 'number';
    },
    expected: 'Tracks a numeric currentCycle'
  }
];

export function runSelfModelBenchmark(state) {
  updateSelfModel(state);
  const results = questions.map(q => {
    const pass = !!q.check(state);
    return {
      id: q.id,
      question: q.question,
      expected: q.expected,
      pass,
      detail: pass ? 'ok' : 'failed check'
    };
  });
  const passed = results.filter(r => r.pass).length;
  return {
    name: 'Athena Self-Model V1',
    passed,
    total: results.length,
    accuracy: results.length ? passed / results.length : 0,
    results,
    note: 'Functional accuracy of self-representation only. Not evidence of consciousness.'
  };
}

// Simple change-detection helper for experiments
export function simulateCapabilityChange(state, removedCapability) {
  const model = ensureSelfModel(state);
  if (!Array.isArray(model.capabilities)) model.capabilities = [];
  model.capabilities = model.capabilities.filter(c => c !== removedCapability);
  model.lastChangeNote = `Simulated removal of capability: ${removedCapability}`;
  return model;
}
