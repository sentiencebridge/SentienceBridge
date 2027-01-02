"""Contrastive three-class training forms for Eden V3.

Balanced start, change, and observation constructions.
Includes multiple establishment and detection variants.
Original base forms are retained separately in the training script.
"""

# Establishment / start constructions
START_CONSTRUCTIONS = [
    '{e} was commissioned at {v}',
    '{e} was established at {v}',
    '{e} was posted to {v}',
    '{e} began service at {v}',
    '{e} was first assigned to {v}',
    '{e} opened its station at {v}',
]

# Movement / change constructions
CHANGE_CONSTRUCTIONS = [
    '{e} was moved to {v}',
    '{e} was shifted to {v}',
    '{e} was transferred to {v}',
    '{e} relocated to {v}',
    '{e} was reassigned to {v}',
    '{e} changed its position to {v}',
]

# Detection / observation constructions
OBSERVATION_CONSTRUCTIONS = [
    '{e} was detected at {v}',
    '{e} was observed at {v}',
    'the scanner flagged {e} at {v}',
    'monitoring picked up {e} at {v}',
    '{e} appeared on the sensor feed at {v}',
    'instruments showed {e} at {v}',
    '{e} triggered an alert at {v}',
    'the feed captured {e} at {v}',
]

RATIONALE = (
    "Balanced contrastive set with multiple establishment, movement, and detection "
    "constructions. Designed to teach operation distinctions rather than single-phrase memorization."
)
