import {choices} from './difficulty-catalog-v71.mjs';import {nextTier} from './player-feedback-v72.mjs';
export function nextChallenge(seed,tier,feedback){const selected=nextTier(tier,feedback);return {tier:selected,...choices(seed)[selected],telemetry:false};}
