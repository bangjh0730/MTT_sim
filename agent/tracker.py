"""Perception: one EKF per detected target, run with the agent's current q."""
import numpy as np

from config.params import V_MAX_TARGET, DT
from envs.ekf import predict, update, init_from_measurement

MIN_HORIZ_RANGE = 30.0   # m


class Track:
    def __init__(self, k, mu, Sigma, t_detect):
        self.k = k
        self.mu, self.Sigma = mu, Sigma
        self.t_detect = t_detect          # slot of first detection (agent's estimate of t_k^0)
        self.last_meas = t_detect         # slot of the last measurement

    @property
    def pos(self):
        return self.mu[:2].copy()

    @property
    def trace_pos(self):
        return float(self.Sigma[0, 0] + self.Sigma[1, 1])


class Tracker:
    def __init__(self, q_filter: float):
        self.q = q_filter
        self.tracks: dict = {}

    def predict_all(self) -> None:
        for tr in self.tracks.values():
            tr.mu, tr.Sigma = predict(tr.mu, tr.Sigma, self.q)

    def ingest(self, obs) -> tuple:
        """Update with this slot's detections and measurements.
        Returns (new target ids, [(k, nis)] innovation statistics of the
        narrow-beam measurements, which feed the motion-model correction)."""
        new, nis = [], []
        t = obs["t"]
        tagged = [(m, False) for m in obs["detections"]] + [(m, True) for m in obs["measurements"]]
        for (_, k, z, R, upos), narrow in tagged:
            if k not in self.tracks:
                mu, S = init_from_measurement(z, R, upos, V_MAX_TARGET ** 2)
                self.tracks[k] = Track(k, mu, S, t)
                new.append(k)
                continue
            if not narrow and z[0] < MIN_HORIZ_RANGE:
                continue     # range-bearing is ill-conditioned right under the UAV
            tr = self.tracks[k]
            mu, S, inn, Sinn = update(tr.mu, tr.Sigma, upos, z, R)
            spd = float(np.hypot(mu[2], mu[3]))
            if spd > V_MAX_TARGET:
                mu[2:] *= V_MAX_TARGET / spd
            tr.mu, tr.Sigma, tr.last_meas = mu, S, t
            if narrow:
                nis.append((k, float(inn @ np.linalg.solve(Sinn, inn))))
        return new, nis

    def drop(self, k) -> None:
        self.tracks.pop(k, None)
