"""Reimer et al., "From Air to Ground: Coordinating UAVs and UGVs in SAR Missions"
(A2G-Coord, greedy algorithm GA).

- UAVs: the map is divided into sections, one per UAV, and each UAV covers its own
  section with a coverage path; it passes the positions of the targets it finds on.
- Teams: visit the reported targets in order of proximity to the team (greedy
  reordering of the target buffer).
- No dedicated tracking: an estimate is updated only when a sweeping UAV passes the
  target again.
"""
import numpy as np

from baselines.common import DirectBaseline


class ReimerBaseline(DirectBaseline):
    def choose_target(self, g, team_pos):
        taken = {k for k in self.serving.values() if k is not None}
        cand = [k for k in self.tracker.tracks if k not in taken]
        if not cand:
            return None
        return min(cand, key=lambda k: float(np.linalg.norm(self.tracker.tracks[k].pos - team_pos)))
