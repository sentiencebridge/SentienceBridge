# Cognitive Lab: foundational learning curriculum (proposal)

Status: experimental; no production changes. Preserve existing identity, memories, worker, and database.

## Goal
Prioritize measurable competence in English, mathematics, and language generally before unrestricted Wikipedia topic exploration. Do not treat stored text or generated fluent-looking sentences as proof of comprehension.

## Sequence
1. English foundations: tokenization, word meanings, simple sentence structure, questions, negation, subject/verb agreement, paraphrase.
2. Math foundations: counting, arithmetic, comparisons, word problems, algebra basics, symbolic reasoning.
3. General language: grammar, semantics, ambiguity, compositional meaning, multilingual transfer only after English baselines.

## Learning loop
For each lesson: present a short licensed or original example; produce an answer; check against a deterministic expected answer; record score, errors, evidence and next lesson. Require held-out evaluation items distinct from training examples. Never grade by keyword overlap alone.

## Evaluation gates
- Vocabulary and sentence meaning: unseen sentence matching and paraphrase/contradiction tests.
- Math: unseen arithmetic and word problems with exact answer checking.
- Language: grammar, negation, references, ambiguity and generalization.
- Report separate accuracy for training and held-out tests; report 'not evaluated' when absent.
- Promote a unit only after >=80% on at least 20 held-out items, twice on separate runs. This is a provisional engineering threshold, not proof of understanding.

## Safety and integration
Keep curriculum changes on a feature branch. Do not alter production schedules, Supabase snapshot, or live worker without a separate review. Avoid claiming that Markov text generation is understanding. A first implementation should add a deterministic lesson/evaluation module and tests, then integrate with the worker after approval.
