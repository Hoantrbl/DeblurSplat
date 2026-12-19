"""Scene identifiers kept verbatim for compatibility with the source data."""

NORMAL = ["blurcozyroom", "blurfactory", "blurpool", "blurtanabata", "blurwine"]
HARD = [
    "EuproStreet",
    "community",
    "libary",
    "restaurant",
    "saipunk",
    "shoppinghall",
    "streetlight",
]
LEVELS = [50000, 125000, 250000, 500000]


def scenes(root):
    for group, names in [("normal", NORMAL), ("hard", HARD)]:
        for name in names:
            yield group, root / "ours" / name
    for task in range(1, 6):
        for level in LEVELS:
            yield "real", root / "real" / f"task{task}" / f"level-{level}"
