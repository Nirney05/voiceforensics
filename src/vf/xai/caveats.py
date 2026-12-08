"""User-facing caveat text. Kept in one place so UI, API and report say the same thing."""

ATTRIBUTION = (
    "Highlighted regions show where this model's score is most sensitive. They are not proof of "
    "manipulation, do not locate edits, and can differ between methods and models."
)
TIMELINE = (
    "Window scores overlap in time (4 s windows, 1 s overlap), so neighbouring values are correlated and "
    "should not be counted as independent evidence. 'Consistent' marks time where every covering window "
    "agrees on the same side of the decision threshold."
)
GLOBAL = (
    "Outputs are statistical estimates from research models, not proof of authenticity or synthesis. "
    "The tool cannot identify speakers and must not be used as legal evidence on its own."
)
CALIBRATION = (
    "Scores are calibrated on validation data from generators seen in training; on unfamiliar generators, "
    "recording conditions or languages they can be over- or under-confident."
)
