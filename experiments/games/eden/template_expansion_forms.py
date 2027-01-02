"""Expanded training templates for Eden V3 template-expansion-only ablation.

These forms were authored independently of the locked 48-case test set.
They expand surface coverage for the three operation classes, with extra
attention to observation language. They do not copy or transform locked-set
sentences.
"""

# Original V42 forms retained as the base.
BASE_FORMS = [
    ['{e} started at {v}', '{e} arrived at {v}', 'initial position of {e} is {v}'],
    ['{e} changed to {v}', '{e} transferred to {v}', '{e} updated to {v}'],
    ['{e} observed {v}', '{e} noticed {v}', '{e} saw {v}'],
]

# Additional surface forms. Phrase families are distinct from the locked set.
EXPANDED_FORMS = [
    # Start — additional establishment patterns
    [
        '{e} began at {v}',
        '{e} was placed at {v}',
        '{e} opened at {v}',
        'first location of {e} is {v}',
        '{e} took position at {v}',
    ],
    # Change — additional modification patterns
    [
        '{e} moved to {v}',
        '{e} relocated to {v}',
        '{e} was moved to {v}',
        '{e} switched to {v}',
        '{e} shifted to {v}',
    ],
    # Observation — primary focus; additional sighting patterns
    [
        '{e} was seen at {v}',
        '{e} appeared at {v}',
        '{e} was spotted at {v}',
        'someone saw {e} at {v}',
        '{e} was visible at {v}',
        '{e} came into view at {v}',
        'a report noted {e} at {v}',
        '{e} was detected at {v}',
    ],
]

# Combined training forms for the ablation.
TRAINING_FORMS = [
    BASE_FORMS[0] + EXPANDED_FORMS[0],
    BASE_FORMS[1] + EXPANDED_FORMS[1],
    BASE_FORMS[2] + EXPANDED_FORMS[2],
]

RATIONALE = {
    "start": "Added establishment verbs and constructions not present in the original three templates.",
    "change": "Added relocation and movement verbs not present in the original three templates.",
    "observation": "Added multiple sighting and visibility constructions to address the 2/12 baseline. These avoid the exact phrase families used in the locked set.",
}
