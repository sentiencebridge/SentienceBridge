"""Arm A: Detection/visibility training with explicit start-preservation examples.

Adds establishment constructions alongside detection templates so the model
sees both categories during training. Does not modify V43.
"""

BASE_START = [
    '{e} started at {v}',
    '{e} arrived at {v}',
    'initial position of {e} is {v}',
]

START_PRESERVATION = [
    '{e} was commissioned at {v}',
    '{e} was established at {v}',
    '{e} was posted to {v}',
    '{e} began service at {v}',
]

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

TRAINING_START = BASE_START + START_PRESERVATION
TRAINING_OBSERVATION = DETECTION_VISIBILITY

RATIONALE = (
    "Arm A: Detection templates plus explicit start-preservation examples "
    "(commissioned, established, posted, began service) to test whether "
    "seeing both categories during training prevents interference."
)
