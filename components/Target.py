import numpy as np
from config.params import F_MAT, q_mat, V_MAX_TARGET, DT, XI


class Target:
    """Ground target moving under a white-noise-acceleration model at walking pace.

    The true process noise intensity q is set per mission by the environment and
    is not known to the agent. Leaves the mission by rescue (utility u_k) or by
    loss after T_SURV (utility 0).
    """

    def __init__(self, target_id, init_pos, init_vel, birth_slot: int, q: float):
        self.id = target_id
        self.state = np.array([init_pos[0], init_pos[1], init_vel[0], init_vel[1]], dtype=float)
        self.birth_slot = int(birth_slot)        # t_k^0
        self.detect_slot = None                  # first detection, None while undetected
        vals, vecs = np.linalg.eigh(q_mat(q))
        self._q_sqrt = vecs @ np.diag(np.sqrt(np.maximum(vals, 0.0)))

    def age_s(self, t_now: int) -> float:
        return (t_now - self.birth_slot) * DT

    def utility(self, t_now: int) -> float:
        return float(np.exp(-self.age_s(t_now) / XI))

    @property
    def pos(self) -> np.ndarray:
        return self.state[:2].copy()

    def step(self, map_size: float, rng) -> None:
        self.state = F_MAT @ self.state + self._q_sqrt @ rng.standard_normal(4)
        spd = np.linalg.norm(self.state[2:])
        if spd > V_MAX_TARGET:
            self.state[2:] *= V_MAX_TARGET / spd
        lo, hi = 0.02 * map_size, 0.98 * map_size
        for d in range(2):
            if self.state[d] < lo:
                self.state[d] = 2 * lo - self.state[d]; self.state[d + 2] *= -1
            elif self.state[d] > hi:
                self.state[d] = 2 * hi - self.state[d]; self.state[d + 2] *= -1
            self.state[d] = min(max(self.state[d], lo), hi)
