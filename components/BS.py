import numpy as np


class BS:
    """Base station: receives the UAV uplinks and hosts the agent."""

    def __init__(self, pos2d):
        self.pos = np.array(pos2d, dtype=float)
