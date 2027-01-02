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
        '{e} commenced at {v}',
        '{e} was stationed at {v}',
        '{e} initiated at {v}',
        'opening position of {e} was {v}',
        '{e} assumed station at {v}',
    ],
    # Change — modification patterns not used in the locked set
    [
        '{e} was repositioned to {v}',
        '{e} altered its location to {v}',
        '{e} was displaced to {v}',
        '{e} converted its position to {v}',
        '{e} was adjusted toward {v}',
    ],
    # Observation — sighting patterns not used in the locked set
    [
        '{e} was viewed at {v}',
        'an observer recorded {e} at {v}',
        '{e} entered the view at {v}',
        'the log shows {e} at {v}',
        '{e} was registered at {v}',
        '{e} was documented at {v}',
        '{e} was noted in the record at {v}',
        'a witness logged {e} at {v}',
    ],
]

# Combined training forms for the ablation.
TRAINING_FORMS = [
    BASE_FORMS[0] + EXPANDED_FORMS[0],
    BASE_FORMS[1] + EXPANDED_FORMS[1],
    BASE_FORMS[2] + EXPANDED_FORMS[2],
]

RATIONALE = {
    "start": "Added establishment constructions (commenced, stationed, initiated, opening position, assumed station) that do not appear in the locked set.",
    "change": "Added modification constructions (repositioned, altered its location, displaced, converted its position, adjusted toward) that do not appear in the locked set.",
    "observation": "Added recording and documentation constructions (viewed, observer recorded, entered the view, log shows, registered, documented, noted in the record, witness logged) that avoid locked-set observation families.",
}
