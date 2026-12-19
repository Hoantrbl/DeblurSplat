"""Paper defaults shared by the CLI, preprocessing, training and evaluation."""

BINS = 40
QUOTA = 125
REAL_POINTS = 1000
VIEWS = 10
THRESHOLD = 0.27
BLUR_WEIGHT = 0.2
EVENT_WEIGHT = 0.005
WARMUP = 3000
STEPS = 20000
LPIPS_NET = "vgg"


def event_active(step: int, warmup: int = WARMUP) -> bool:
    """Training steps are one-based. Step 3001 is the first guided update."""
    return step > warmup


def position_lr(step: int, scale: float) -> float:
    """Original 3D-GS position schedule (472689c), evaluated before each update."""
    return scale * 1.6e-4 * 0.01 ** (min(step, 30000) / 30000)
