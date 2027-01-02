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
        '{e} transitioned to {v}',
        '{e} was redirected to {v}',
        '{e} altered location to {v}',
        '{e} was reassigned toward {v}',
        '{e} adjusted to {v}',
    ],
    # Observation — sighting patterns not used in the locked set
    [
        '{e} was viewed at {v}',
        '{e} was sighted near {v}',
        'an observer recorded {e} at {v}',
        '{e} was visible near {v}',
        '{e} entered the view at {v}',
        'the log shows {e} at {v}',
        '{e} was registered at {v}',
        '{e} was present at {v}',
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
    "change": "Added modification constructions (transitioned, redirected, altered location, reassigned toward, adjusted) that do not appear in the locked set.",
    "observation": "Added sighting and visibility constructions (viewed, sighted near, observer recorded, visible near, entered the view, log shows, registered, present) that avoid the locked-set observation families.",
}
