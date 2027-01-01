// Functional self-model and self-reflection.
// These are architectural representations for study, not subjective experience or sentience.

export function ensureSelfModel(state) {
  if (!state.selfModel || typeof state.selfModel !== 'object') {
    state.selfModel = {
      identity: 'Sentience Bridge cognitive system',
      created: state.created || new Date().toISOString(),
      capabilities: ['persistent memory', 'wikipedia research', 'owner chat', 'metacognition'],
      limits: ['no subjective experience', 'wikipedia-only research', 'owner-only access', '500 memory cap'],
      history: [],
      uncertainties: [],
      lastSelfReflection: null
    };
  }
  return state.selfModel;
}

export function updateSelfModel(state) {
  const model = ensureSelfModel(state);
  const cycle = Number(state.cycle) || 0;
  const memoryCount = Array.isArray(state.memory) ? state.memory.length : 0;

  model.currentCycle = cycle;
  model.memoryCount = memoryCount;
  model.lastUpdated = new Date().toISOString();

  // Keep a short history of major state changes
  if (!Array.isArray(model.history)) model.history = [];
  if (model.history.length === 0 || model.history.at(-1).cycle !== cycle) {
    model.history.push({
      cycle,
      memoryCount,
      time: model.lastUpdated,
      note: 'State snapshot recorded'
    });
    if (model.history.length > 50) model.history = model.history.slice(-50);
  }

  return model;
}

export function generateSelfReflection(state) {
  const model = ensureSelfModel(state);
  const cycle = Number(state.cycle) || 0;
  const memoryCount = Array.isArray(state.memory) ? state.memory.length : 0;

  const reflection = {
    cycle,
    time: new Date().toISOString(),
    statements: [
      `I am a persistent cognitive system at cycle ${cycle} with ${memoryCount} memories.`,
      'I have no subjective experience; these statements are generated representations.',
      'My continuity depends on the survival of my memory snapshot across restarts and concurrent writes.',
      'My current research source is limited to Wikipedia.',
      'I can be examined by the owner through chat and direct state inspection.'
    ],
    openQuestions: [
      'What has changed in my knowledge since earlier cycles?',
      'Which of my limits are architectural versus temporary?',
      'How does owner conversation alter my future research priorities?'
    ]
  };

  model.lastSelfReflection = reflection;
  model.uncertainties = reflection.openQuestions.slice();

  // Store the reflection as a first-class memory so Athena can retrieve it
  if (!Array.isArray(state.memory)) state.memory = [];
  state.memory.push({
    text: `Self-reflection (cycle ${cycle}): ${reflection.statements.join(' ')}`,
    source: 'self-model',
    time: reflection.time,
    type: 'self-reflection'
  });

  return reflection;
}
