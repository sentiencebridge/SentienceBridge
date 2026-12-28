# Cognitive Lab: self-model and belief revision (isolated experiment)

This branch implements deterministic, read-only functions. It does **not** connect to Supabase, the live Observatory, private memories, or the autonomous worker.

- `cognitive-self-model.mjs`: records task outcomes with explicit provenance, produces smoothed reliability estimates by capability, and appends an immutable-style revision history.
- `cognitive-belief-revision.mjs`: tracks explicit supporting and contradicting claims, requires independent sources for provisional assessments, retains original evidence, and marks unresolved conflicts as contested.

## Research limitations
These are bookkeeping and calibration mechanisms, not evidence of self-awareness, subjective experience, or learning without feedback. Evidence-source independence is approximated by source identifiers and must be validated before any real deployment. Assessments are provisional; this implementation is not a truth engine.

## Before integration
Test with held-out task predictions, compare a frozen control, protect owner-only access, inspect for data leakage, and resolve Observatory bug SB-012. Never overwrite production cognitive memories.
