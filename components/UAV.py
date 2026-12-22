import numpy as np
from config.params import DT, H, V_MAX


class UAV:
    """UAV at fixed altitude H. Flies straight toward the waypoint it is given at
    V_MAX (low-level flight control is left to the onboard controller)."""

    def __init__(self, uav_id, init_pos):
        self.id = uav_id
        self.pos = np.array(init_pos, dtype=float)

    @property
    def pos3d(self) -> np.ndarray:
        return np.array([self.pos[0], self.pos[1], H])

    def fly_to(self, waypoint, map_size: float) -> None:
        if waypoint is None:
            return
        d_vec = np.asarray(waypoint, dtype=float) - self.pos
        d = float(np.linalg.norm(d_vec))
        if d > 1e-9:
            self.pos = self.pos + min(V_MAX * DT, d) * d_vec / d
        self.pos = np.clip(self.pos, 0.0, map_size)
