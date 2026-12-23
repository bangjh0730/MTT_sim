"""Li et al., "Air-Sea Cross-Domain Cooperative Maritime Search and Rescue: A
Closed-Loop-Based Approach," IEEE TVT 2026 -- Belief-Gated Dynamic Target Screening.

For a free rescue team j and a detected target k:
  travel horizon     tau_jk = ||p_j - p_k|| / v_j                                (30)
  temporal gate      chi_jk = 1[ t + tau_jk <= T_surv ]                            (32)
  spatial gate       g_jk   = P( || x_k(t + tau_jk) - p_pred || <= r_g )            (34)
k is a dispatch candidate for j only if chi_jk = 1 and g_jk >= delta; otherwise no
rescue is assigned to j for k for now. Li et al. predict with particles; here the
EKF covariance is propagated over tau_jk and g_jk is evaluated for the resulting
Gaussian. Among the candidates, the earliest arrival is chosen (Li et al. choose with
a learned policy). UAVs sweep fixed sections as in Reimer et al., because Li et al.
assign UAVs with a learned policy rather than a rule.
"""
import numpy as np

from config.params import DT, T_SURV, R_G, V_TEAM
from agent.world_model import propagate_cov
from baselines.common import DirectBaseline

DELTA = 0.9          # gate confidence


def gate_probability(Sigma_pos):
    """P(||e|| <= r_g) for e ~ N(0, Sigma_pos), with the isotropic approximation
    sigma^2 = tr(Sigma_pos) / 2."""
    s2 = max(float(np.trace(Sigma_pos)) / 2.0, 1e-9)
    return 1.0 - np.exp(-R_G ** 2 / (2.0 * s2))


class BGDTSBaseline(DirectBaseline):
    def choose_target(self, g, team_pos):
        now = self._now
        taken = {k for k in self.serving.values() if k is not None}
        best, best_tau = None, np.inf
        for k, tr in self.tracker.tracks.items():
            if k in taken:
                continue
            tau = float(np.linalg.norm(team_pos - tr.pos)) / V_TEAM
            if now + tau - tr.t_detect * DT > T_SURV:           # temporal gate (age since detection)
                continue
            S = propagate_cov(tr.Sigma, tau, self.corrector.q_model)
            if gate_probability(S[:2, :2]) < DELTA:             # spatial gate
                continue
            if tau < best_tau:
                best, best_tau = k, tau
        return best

    def step(self, obs):
        self._now = obs["t"] * DT
        return super().step(obs)
