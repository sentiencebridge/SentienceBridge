"""Detection/visibility-only training templates for Eden V3 targeted ablation.

These forms expand observation coverage for detection and visibility phrasing.
They do not include reporting/recording or ambiguous-appearance constructions.
They do not copy wording from the locked set or the prior diagnostic set.
"""

# Base observation forms retained from V42.
BASE_OBSERVATION = [
    '{e} observed {v}',
    '{e} noticed {v}',
    '{e} saw {v}',
]

# Detection/visibility expansions (distinct from locked set and prior diagnostic).
DETECTION_VISIBILITY = [
    'the scanner flagged {e} at {v}',
    '{e} registered on the detector at {v}',
    'monitoring picked up {e} at {v}',
    '{e} appeared on the sensor feed at {v}',
    'the system detected {e} at {v}',
    '{e} was acquired by the tracker at {v}',
    'instruments showed {e} at {v}',
    '{e} triggered an alert at {v}',
]

TRAINING_OBSERVATION = BASE_OBSERVATION + DETECTION_VISIBILITY

RATIONALE = (
    "Targeted expansion of detection and visibility phrasing only. "
    "Does not include reporting, recording, or ambiguous-appearance forms. "
    "Designed to test whether detection-specific templates improve observation "
    "without collateral damage to start or change."
)
