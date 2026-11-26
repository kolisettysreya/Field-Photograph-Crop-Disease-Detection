"""Hand-specified pixel expectations independent of the production corruption functions."""

EXPECTED_UNIFORM_CENTER = {
    "clean": (100, 100, 100),
    "low_light": (35, 35, 35),
    "overexposed": (170, 170, 170),
    "blur": (100, 100, 100),
    "occlusion": (28, 35, 25),
}
