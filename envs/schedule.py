import numpy as np
from config.params import P_BIRTH, BIRTH_END_SLOT


class DisturbanceSchedule:
    """Pre-drawn birth times for one episode, so the arriving load is identical
    across methods for a given seed. No births after BIRTH_END_SLOT, so targets
    appearing near the end do not count as unrescued by construction."""

    def __init__(self, seed, T: int, p_birth: float = P_BIRTH):
        rng = np.random.default_rng(0 if seed is None else seed)
        self.births = {t for t in range(1, T + 1)
                       if rng.random() < p_birth and t <= BIRTH_END_SLOT}
