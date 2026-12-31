"""Shared pieces for the direct-control baselines (Reimer, BG-DTS): the same
perception (EKF tracker with online q correction) as the proposed agent, so that
only the decision making differs."""
import numpy as np

from config.params import DT, R_D, NUM_UAVS
from agent.tracker import Tracker
from agent.reflection import MotionModelCorrector


def section_sweep_waypoints(i, n_uavs, L):
    """Reimer et al.: the map is split into one section per UAV and each UAV covers its
    own section with a coverage path. Lanes are 2 r_d apart (the sensing swath)."""
    x0, x1 = i * L / n_uavs, (i + 1) * L / n_uavs
    xs = np.arange(x0 + R_D, x1, 2 * R_D)
    if xs.size == 0:
        xs = np.array([(x0 + x1) / 2])
    wps = []
    for j, x in enumerate(xs):
        ys = (R_D, L - R_D) if j % 2 == 0 else (L - R_D, R_D)
        wps += [np.array([x, ys[0]]), np.array([x, ys[1]])]
    return wps


class DirectBaseline:
    """Per-slot controller with the attributes the runner and diagnostics expect."""

    def __init__(self, q_mode="full"):
        self.q_mode = q_mode
        self.recorder = None

    def reset(self, env, q_true):
        self.corrector = MotionModelCorrector(self.q_mode, q_true)
        self.tracker = Tracker(self.corrector.q_filter)
        self.uav_ids, self.team_ids = sorted(env.uavs), sorted(env.teams)
        self.L = env.map_size
        self.wps = {i: section_sweep_waypoints(i, len(self.uav_ids), self.L) for i in self.uav_ids}
        self.wp_idx = {i: 0 for i in self.uav_ids}
        self.serving = {g: None for g in self.team_ids}
        self.n_events, self.event_counts, self.decision_times, self.chain_log = 0, {}, [], []

    def perceive(self, obs):
        if obs["t"] > 0:
            self.tracker.predict_all()
        new, nis = self.tracker.ingest(obs)
        self.corrector.observe(nis, obs["t"])
        self.tracker.q = self.corrector.q_filter
        for k, _, _ in obs["rescued"]:
            self.tracker.drop(k)
        for k in obs["lost"]:
            self.tracker.drop(k)
        for g, k in self.serving.items():
            if k is not None and k not in self.tracker.tracks:
                self.serving[g] = None
        return new

    def sweep_command(self, i, pos):
        wp = self.wps[i][self.wp_idx[i]]
        if np.linalg.norm(wp - pos) < 1.0:
            self.wp_idx[i] = (self.wp_idx[i] + 1) % len(self.wps[i])
            wp = self.wps[i][self.wp_idx[i]]
        return {"waypoint": wp, "measure": None}

    def team_commands(self):
        return {g: ({"serving": k, "goal": self.tracker.tracks[k].pos} if k is not None
                    else {"serving": None, "goal": None}) for g, k in self.serving.items()}

    def choose_target(self, g, team_pos):
        raise NotImplementedError

    def step(self, obs):
        self.perceive(obs)
        updated = False                      # a new assignment is sent to a team
        for g in self.team_ids:
            if self.serving[g] is None:
                k = self.choose_target(g, obs["team_pos"][g])
                if k is not None:
                    self.serving[g] = k
                    self.n_events += 1
                    updated = True
        return {"uav": {i: self.sweep_command(i, obs["uav_pos"][i]) for i in self.uav_ids},
                "team": self.team_commands(), "plan_update": updated}
