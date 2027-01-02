"""Expanded training templates for Eden V3 template-expansion-only ablation.

These forms expand surface coverage while avoiding phrase families that appear
in the locked 48-case set. They do not copy locked-set wording.
"""

# Original V42 forms retained as the base.
BASE_FORMS = [
    ['{e} started at {v}', '{e} arrived at {v}', 'initial position of {e} is {v}'],
    ['{e} changed to {v}', '{e} transferred to {v}', '{e} updated to {v}'],
    ['{e} observed {v}', '{e} noticed {v}', '{e} saw {v}'],
]

# Additional surface forms chosen to avoid locked-set phrase families.
EXPANDED_FORMS = [
    # Start — establishment patterns not used in the locked set
    [
        '{e} commenced operations at {v}',
        '{e} was posted to {v}',
        '{e} launched from {v}',
        'starting coordinates of {e} were {v}',
        '{e} occupied {v} at launch',
    ],
    # Change — modification patterns not used in the locked set
    [
        '{e} was repositioned to {v}',
        '{e} altered its location to {v}',
        '{e} was displaced to {v}',
        '{e} converted its position to {v}',
        '{e} was adjusted toward {v}',
    ],
    # Observation — patterns distinct from locked observation families
    [
        '{e} was monitored at {v}',
        'sensors picked up {e} at {v}',
        '{e} was tracked to {v}',
        'the feed captured {e} at {v}',
        '{e} was logged by system at {v}',
        '{e} registered on instruments at {v}',
        '{e} was confirmed by scan at {v}',
        'monitoring noted {e} at {v}',
    ],
]

# Combined training forms for the ablation.
TRAINING_FORMS = [
    BASE_FORMS[0] + EXPANDED_FORMS[0],
    BASE_FORMS[1] + EXPANDED_FORMS[1],
    BASE_FORMS[2] + EXPANDED_FORMS[2],
]

RATIONALE = {
    "start": "Added establishment constructions (commenced operations, posted to, launched from, starting coordinates, occupied at launch) that do not appear in the locked set.",
    "change": "Added modification constructions (repositioned, altered its location, displaced, converted its position, adjusted toward) that do not appear in the locked set.",
    "observation": "Added instrument and monitoring constructions (monitored, sensors picked up, tracked, feed captured, logged by system, registered on instruments, confirmed by scan, monitoring noted) that avoid locked-set observation families and the original diagnostic wording.",
}
