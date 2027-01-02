"""Arm B: Detection/visibility training with establishment-adjacent forms filtered out.

Uses detection templates that avoid wording close to establishment constructions.
Does not modify V43.
"""

BASE_START = [
    '{e} started at {v}',
    '{e} arrived at {v}',
    'initial position of {e} is {v}',
]

# Detection forms chosen to avoid establishment-adjacent verbs and constructions.
FILTERED_DETECTION = [
    'the scanner flagged {e} at {v}',
    'monitoring picked up {e} at {v}',
    '{e} appeared on the sensor feed at {v}',
    'instruments showed {e} at {v}',
    '{e} triggered an alert at {v}',
    'the feed captured {e} at {v}',
    'sensors registered {e} at {v}',
    '{e} was tracked to {v}',
]

TRAINING_START = BASE_START
TRAINING_OBSERVATION = FILTERED_DETECTION

RATIONALE = (
    "Arm B: Detection templates with establishment-adjacent forms filtered out. "
    "Tests whether removing wording close to establishment verbs reduces interference "
    "without adding explicit preservation examples."
)
