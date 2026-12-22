import numpy as np
from config.params import P_BIRTH


class DisturbanceSchedule:
    """Pre-drawn birth times for one episode, so the arriving load is identical
    across methods for a given seed."""

    def __init__(self, seed, T: int):
        rng = np.random.default_rng(0 if seed is None else seed)
        self.births = {t for t in range(1, T + 1) if rng.random() < P_BIRTH}
