import numpy as np
from config.params import DT, V_TEAM


class Team:
    """Ground rescue team. Drives straight toward the target point it is given
    (the latest estimate of the target it serves) at V_TEAM."""

    def __init__(self, team_id, init_pos):
        self.id = team_id
        self.pos = np.array(init_pos, dtype=float)
        self.serving = None        # target id, or None when free
        self.goal = None           # 2D target point
        self.move_slots = 0
        self.idle_slots = 0

    def step(self) -> None:
        if self.goal is None:
            self.idle_slots += 1
            return
        d_vec = np.asarray(self.goal, dtype=float) - self.pos
        d = float(np.linalg.norm(d_vec))
        if d > 1e-9:
            self.pos = self.pos + min(V_TEAM * DT, d) * d_vec / d
        self.move_slots += 1
